from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.review_perturbed_audio_vertex import (
    DIMENSIONS,
    EVIDENCE_CLASS,
    SIDECAR_NAME,
    AudioEvidenceError,
    main,
    run,
)


class FakeModels:
    def __init__(self) -> None:
        self.calls = 0

    async def generate_content(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            text=json.dumps(
                {
                    "verdict": "PASS",
                    "confidence": 0.9,
                    "intended_effect_present": None,
                    "unintended_truncation": False,
                    "findings": [],
                    "rationale": "No issue detected.",
                }
            ),
            response_id=f"response-{self.calls}",
            model_version="gemini-3.7-flash-001",
        )


class FakeClient:
    def __init__(self) -> None:
        self.models = FakeModels()
        self.aio = SimpleNamespace(models=self.models)


def _write_wav(path: Path, *, duration_ms: int = 1000, silent: bool = False) -> None:
    sample_rate = 24_000
    sample_count = duration_ms * sample_rate // 1000
    if silent:
        pcm = bytes(sample_count * 2)
    else:
        samples = (
            int(12_000 * math.sin(2 * math.pi * 440 * index / sample_rate))
            for index in range(sample_count)
        )
        pcm = struct.pack(f"<{sample_count}h", *samples)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(pcm)


def _write_bundle(
    root: Path,
    *,
    duration_ms: int = 1000,
    manifest_duration_ms: int | None = None,
    silent: bool = False,
) -> Path:
    trial = root / "trial-noise-cafe-6db-1"
    trial.mkdir(parents=True)
    wav_path = trial / "conversation.wav"
    _write_wav(wav_path, duration_ms=duration_ms, silent=silent)
    declared_duration = manifest_duration_ms or duration_ms
    manifest = {
        "format_version": 3,
        "channels": {
            "agent": {"timeline_origin_ms": 100.0},
            "conversation": {
                "filename": "conversation.wav",
                "duration_ms": declared_duration,
            },
        },
        "bus_time_ms_at_close": 100.0 + declared_duration,
    }
    (trial / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    events = [
        {"timestamp_ms": 100.0, "type": "user_speech_start"},
        {"timestamp_ms": 100.0 + declared_duration - 10, "type": "agent_speech_end"},
    ]
    (trial / "bus_events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )
    (trial / "trial_result.json").write_text(
        json.dumps({"perturbation_id": "noise-cafe-6db"}),
        encoding="utf-8",
    )
    return wav_path


async def _run(root: Path, client: FakeClient):
    return await run(
        root,
        concurrency=2,
        project="test-project",
        location="global",
        model="gemini-3.7-flash",
        client=client,
    )


@pytest.mark.asyncio
async def test_valid_audio_is_digest_bound_and_persisted_as_supplemental_sidecar(
    tmp_path: Path,
) -> None:
    wav_path = _write_bundle(tmp_path)
    original_wav = wav_path.read_bytes()
    original_events = (wav_path.parent / "bus_events.jsonl").read_bytes()
    client = FakeClient()

    results = await _run(tmp_path, client)

    assert client.models.calls == len(DIMENSIONS)
    assert len(results) == 1
    sidecar_path = wav_path.parent / SIDECAR_NAME
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar["target_audio_sha256"] == hashlib.sha256(original_wav).hexdigest()
    assert sidecar["reviewer_model_id"] == "google/gemini-3.7-flash"
    assert sidecar["evidence_class"] == EVIDENCE_CLASS
    assert sidecar["duration_ms"] == 1000.0
    assert sidecar["verdict"] == "PASS"
    assert {review["model_response_id"] for review in sidecar["reviews"]} == {
        f"response-{index}" for index in range(1, len(DIMENSIONS) + 1)
    }
    assert wav_path.read_bytes() == original_wav
    assert (wav_path.parent / "bus_events.jsonl").read_bytes() == original_events


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "silent, manifest_duration_ms, expected_reason",
    [
        (True, None, "active signal"),
        (False, 1300, "differs from manifest"),
    ],
)
async def test_invalid_physical_audio_is_inconclusive_without_a_model_call(
    tmp_path: Path,
    silent: bool,
    manifest_duration_ms: int | None,
    expected_reason: str,
) -> None:
    wav_path = _write_bundle(
        tmp_path,
        silent=silent,
        manifest_duration_ms=manifest_duration_ms,
    )
    client = FakeClient()

    results = await _run(tmp_path, client)

    assert client.models.calls == 0
    assert results[0]["verdict"] == "INCONCLUSIVE"
    assert expected_reason in results[0]["physical_preflight"]["reason"]
    assert (wav_path.parent / SIDECAR_NAME).exists()


@pytest.mark.asyncio
async def test_corrupt_wav_is_inconclusive_without_a_model_call(tmp_path: Path) -> None:
    wav_path = _write_bundle(tmp_path)
    wav_path.write_bytes(b"not-a-wave")
    client = FakeClient()

    results = await _run(tmp_path, client)

    assert client.models.calls == 0
    assert results[0]["verdict"] == "INCONCLUSIVE"
    assert "valid RIFF/WAV" in results[0]["physical_preflight"]["reason"]


@pytest.mark.asyncio
async def test_existing_sidecar_refuses_all_review_calls_before_work_starts(tmp_path: Path) -> None:
    wav_path = _write_bundle(tmp_path)
    sidecar = wav_path.parent / SIDECAR_NAME
    sidecar.write_text("{}\n", encoding="utf-8")
    client = FakeClient()

    with pytest.raises(AudioEvidenceError, match="refusing to overwrite"):
        await _run(tmp_path, client)

    assert client.models.calls == 0
    assert sidecar.read_text(encoding="utf-8") == "{}\n"


@pytest.mark.asyncio
async def test_missing_model_response_identity_can_never_become_a_pass(tmp_path: Path) -> None:
    _write_bundle(tmp_path)

    class MissingIdentityModels(FakeModels):
        async def generate_content(self, **kwargs):
            response = await super().generate_content(**kwargs)
            response.response_id = None
            return response

    client = FakeClient()
    client.models = MissingIdentityModels()
    client.aio = SimpleNamespace(models=client.models)

    results = await _run(tmp_path, client)

    assert client.models.calls == len(DIMENSIONS)
    assert results[0]["verdict"] == "INCONCLUSIVE"
    assert all(review["model_response_id"] is None for review in results[0]["reviews"])


def test_reviewer_cli_defaults_to_no_call_no_write_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_bundle(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("Vertex client must not be created without --yes")

    monkeypatch.setattr("scripts.review_perturbed_audio_vertex.genai.Client", forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review_perturbed_audio_vertex.py",
            str(tmp_path),
            "--project",
            "test-project",
            "--model",
            "gemini-3.7-flash",
        ],
    )

    main()

    output = json.loads(capsys.readouterr().out)
    assert output["dry_run"] is True
    assert output["evidence_class"] == EVIDENCE_CLASS
    assert not (wav_path.parent / SIDECAR_NAME).exists()
