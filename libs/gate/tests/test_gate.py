"""Gate pipeline: short-circuit order, WAV slicing, report persistence."""

from __future__ import annotations

import io
import json
import wave

import pytest
from eval_gate import GATE_REPORT_FILENAME, next_action, read_wav, run_gate, slice_user_turns
from gate_fixtures import (
    SAMPLE_RATE,
    FakeBFJudge,
    FakeUSFJudge,
    default_bus_events,
    make_user_wav,
    write_artifacts,
)

# ---------------------------------------------------------------- full pass


async def test_all_pass_verdict_score(tmp_path, scenario):
    artifacts = write_artifacts(tmp_path / "t1")
    bf, usf = FakeBFJudge(), FakeUSFJudge()
    report = await run_gate(artifacts, scenario, bf_judge=bf, usf_judge=usf)
    assert report.verdict == "score"
    assert report.stage is None
    assert not report.agent_failure
    assert len(bf.calls) == 1
    assert len(usf.calls) == 1
    # The conversation trace reached the BF judge with agent content.
    assert "FL200" in bf.calls[0]["conversation_trace"]
    # gate_report.json persisted with the verdict.
    persisted = json.loads((artifacts / GATE_REPORT_FILENAME).read_text())
    assert persisted["verdict"] == "score"
    assert persisted["speech_fidelity"]["min_rating"] == 3


async def test_gate_report_carries_verified_instrument_series_key(tmp_path, scenario):
    artifacts = write_artifacts(tmp_path / "series")
    trial_result_path = artifacts / "trial_result.json"
    trial_result = json.loads(trial_result_path.read_text())
    trial_result["usage"] = {"condition_evidence": {"instrument_series_key": "a" * 64}}
    trial_result_path.write_text(json.dumps(trial_result))

    report = await run_gate(artifacts, scenario, bf_judge=FakeBFJudge(), usf_judge=FakeUSFJudge())

    assert report.instrument_series_key == "a" * 64
    persisted = json.loads((artifacts / GATE_REPORT_FILENAME).read_text())
    assert persisted["instrument_series_key"] == "a" * 64


async def test_historical_null_usage_remains_gate_readable(tmp_path, scenario):
    artifacts = write_artifacts(tmp_path / "legacy-null-usage")
    trial_result_path = artifacts / "trial_result.json"
    trial_result = json.loads(trial_result_path.read_text())
    trial_result["usage"] = None
    trial_result_path.write_text(json.dumps(trial_result))

    report = await run_gate(artifacts, scenario, bf_judge=FakeBFJudge(), usf_judge=FakeUSFJudge())

    assert report.verdict == "score"
    assert report.instrument_series_key is None


async def test_behavioral_gate_uses_authored_not_agent_heard_user_text(tmp_path, scenario):
    bus = default_bus_events()
    audit = [
        {
            "timestamp_ms": 3100,
            "type": "input_transcription",
            "text": "unintelligible corrupted digits",
            "finished": True,
        },
        {
            "timestamp_ms": 4100,
            "type": "output_transcription",
            "text": "I found flight FL200.",
            "finished": True,
        },
    ]
    artifacts = write_artifacts(tmp_path / "t1", bus_events=bus, audit_events=audit)
    bf, usf = FakeBFJudge(), FakeUSFJudge()

    await run_gate(artifacts, scenario, bf_judge=bf, usf_judge=usf)

    trace = bf.calls[0]["conversation_trace"]
    assert "Move me to flight FL200 please." in trace
    assert "unintelligible corrupted digits" not in trace


async def test_speech_gate_uses_dry_caller_audio_when_available(tmp_path, scenario):
    artifacts = write_artifacts(tmp_path / "t1")
    make_user_wav(artifacts / "user_dry.wav", 12_000.0)
    seen: list[str] = []

    def recording_reader(path):
        seen.append(path.name)
        return read_wav(path)

    report = await run_gate(
        artifacts,
        scenario,
        bf_judge=FakeBFJudge(),
        usf_judge=FakeUSFJudge(),
        user_wav_reader=recording_reader,
    )

    assert seen == ["user_dry.wav"]
    assert report.speech_fidelity["audio_source"] == "user_dry.wav"


# ------------------------------------------------------------ short-circuits


async def test_stage1_fail_short_circuits_judges(tmp_path, scenario):
    artifacts = write_artifacts(tmp_path / "t1", end_reason="sim_error")
    bf, usf = FakeBFJudge(), FakeUSFJudge()
    report = await run_gate(artifacts, scenario, bf_judge=bf, usf_judge=usf)
    assert report.verdict == "rerun"
    assert report.stage == 1
    assert bf.calls == []  # stage 1 is free: no judge tokens spent
    assert usf.calls == []
    assert json.loads((artifacts / GATE_REPORT_FILENAME).read_text())["stage"] == 1


async def test_stage2_flag_short_circuits_stage3(tmp_path, scenario):
    artifacts = write_artifacts(tmp_path / "t1")
    bf = FakeBFJudge(flags={"premature_ending": True})
    usf = FakeUSFJudge()
    report = await run_gate(artifacts, scenario, bf_judge=bf, usf_judge=usf)
    assert report.verdict == "rerun"
    assert report.stage == 2
    assert "premature_ending" in report.detail
    assert len(bf.calls) == 1
    assert usf.calls == []  # stage 3 never ran


async def test_stage3_rating1_reruns(tmp_path, scenario):
    artifacts = write_artifacts(tmp_path / "t1")
    report = await run_gate(
        artifacts, scenario, bf_judge=FakeBFJudge(), usf_judge=FakeUSFJudge(ratings=[3, 1])
    )
    assert report.verdict == "rerun"
    assert report.stage == 3


async def test_agent_never_responded_proceeds_without_judges(tmp_path, scenario):
    bus = [e for e in default_bus_events() if not e["type"].startswith("agent_")]
    artifacts = write_artifacts(tmp_path / "t1", end_reason="timeout", bus_events=bus)
    bf, usf = FakeBFJudge(), FakeUSFJudge()
    report = await run_gate(artifacts, scenario, bf_judge=bf, usf_judge=usf)
    assert report.verdict == "score"  # scoreable agent failure, not a rerun
    assert report.agent_failure
    assert bf.calls == [] and usf.calls == []


# -------------------------------------------------------------- WAV slicing


def _wav_duration_ms(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        return w.getnframes() / w.getframerate() * 1000.0


def test_slicing_durations_and_offsets(tmp_path):
    make_user_wav(tmp_path / "user.wav", 12_000.0)
    wav = read_wav(tmp_path / "user.wav")
    from eval_metrics import load_bus_events  # dict rows also accepted; use models

    (tmp_path / "bus.jsonl").write_text("".join(json.dumps(e) + "\n" for e in default_bus_events()))
    turns = slice_user_turns(load_bus_events(tmp_path / "bus.jsonl"), wav)

    # Noise-only turn 3 skipped: only the two intended turns are judged.
    assert [t[0] for t in turns] == [1, 2]
    d1, d2 = _wav_duration_ms(turns[0][2]), _wav_duration_ms(turns[1][2])
    assert d1 == pytest.approx(2000.0, abs=1.0)  # 1000ms -> 3000ms
    assert d2 == pytest.approx(2500.0, abs=1.0)  # 6000ms -> 8500ms
    assert turns[0][3] == pytest.approx(2000.0)

    # Position check: first sample of turn 1 slice is frame 16000 (t=1000ms).
    with wave.open(io.BytesIO(turns[0][2]), "rb") as w:
        first = int.from_bytes(w.readframes(1), "little")
    assert first == (round(1.0 * SAMPLE_RATE) * 1) & 0x7FFF == 16_000


def test_slicing_clamps_to_recording(tmp_path):
    make_user_wav(tmp_path / "user.wav", 2000.0)  # shorter than the bus span
    wav = read_wav(tmp_path / "user.wav")
    turns = slice_user_turns(default_bus_events(), wav)  # dict rows path
    assert [t[0] for t in turns] == [1, 2]
    assert _wav_duration_ms(turns[0][2]) == pytest.approx(1000.0, abs=1.0)  # 1000..2000
    assert _wav_duration_ms(turns[1][2]) == 0.0  # entirely past EOF -> empty


def test_slicing_subtracts_wav_timeline_origin(tmp_path):
    make_user_wav(tmp_path / "user.wav", 12_000.0)
    wav = read_wav(tmp_path / "user.wav")

    turns = slice_user_turns(default_bus_events(), wav, timeline_origin_ms=500.0)

    with wave.open(io.BytesIO(turns[0][2]), "rb") as w:
        first = int.from_bytes(w.readframes(1), "little")
    assert first == (round(0.5 * SAMPLE_RATE) * 1) & 0x7FFF == 8_000
    assert _wav_duration_ms(turns[0][2]) == pytest.approx(2000.0, abs=1.0)


# ---------------------------------------------------------------- regen cap


def test_next_action_cap():
    assert next_action({"rerun_count": 0}) == "requeue"
    assert next_action({"rerun_count": 2}) == "requeue"
    assert next_action({"rerun_count": 3}) == "failed_infra"
    assert next_action({"rerun_count": 7}) == "failed_infra"

    class Row:
        rerun_count = 1

    assert next_action(Row()) == "requeue"
