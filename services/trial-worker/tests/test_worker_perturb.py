"""Phase-11 worker wiring: barge-in, accent/behavior directives, perturbed E2E.

Mirrors ``test_worker.py`` (VirtualClock + fully faked network surfaces) and
reuses its helpers/fakes directly.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
from audiobus.types import VirtualClock
from eval_mocks.airline import AIRLINE_IGNORE_FIELDS, airline_toolset
from eval_schemas import BargeInSpec, DegradationSpec, NoiseSpec, PerturbationSpec
from test_worker import (
    AGENT_UTTERANCE_MS,
    FakeBrainClient,
    FakeTtsAdapter,
    brain_response,
    drive_to_completion,
    make_spec,
    read_jsonl,
    scripted_airline_session,
)
from trial_worker import TrialWorker
from trial_worker.fakes import FakeLiveClient


class ProfileRecordingTts(FakeTtsAdapter):
    """FakeTtsAdapter that also records which voice profile each turn used."""

    def __init__(self) -> None:
        super().__init__()
        self.profiles: list[str] = []

    async def synthesize(self, text: str, profile: Any) -> bytes:
        self.profiles.append(profile.name)
        return await super().synthesize(text, profile)


def happy_brain() -> FakeBrainClient:
    return FakeBrainClient(
        [
            brain_response("Hi, I need to rebook my booking QF7HK2 from FL100 to FL200 please."),
            brain_response("Sure. The code is Q F 7 H K 2, and my last name is Nakamura."),
            brain_response("That's perfect, thank you so much. Goodbye!", "goal_resolved"),
        ]
    )


async def run_trial(
    tmp_path: Path,
    *,
    perturbation: PerturbationSpec | None = None,
    tts: FakeTtsAdapter | None = None,
    **spec_overrides: Any,
) -> tuple[Any, Any, VirtualClock]:
    clock = VirtualClock()
    spec = make_spec(tmp_path, perturbation=perturbation, **spec_overrides)
    result = await drive_to_completion(
        TrialWorker().run(
            spec,
            live_client=FakeLiveClient(sessions=[scripted_airline_session()]),
            genai_client=happy_brain(),
            toolset=airline_toolset(),
            tts_adapter=tts or FakeTtsAdapter(),
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )
    return result, spec, clock


def wav_rms(path: Path) -> float:
    with wave.open(str(path)) as w:
        pcm = w.readframes(w.getnframes())
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    return float(np.sqrt(np.mean(x**2))) if x.size else 0.0


def wav_noise_floor(path: Path, frame_ms: int = 20) -> float:
    """RMS of the quietest 20% of frames — the between-utterance floor."""
    with wave.open(str(path)) as w:
        pcm = w.readframes(w.getnframes())
        rate = w.getframerate()
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    n = rate * frame_ms // 1000
    frames = x[: len(x) // n * n].reshape(-1, n)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    quietest = np.sort(frame_rms)[: max(1, len(frame_rms) // 5)]
    return float(np.mean(quietest))


# ------------------------------------------------------------------ barge-in


async def test_barge_in_prob_one_interrupts_within_bounds(tmp_path: Path) -> None:
    min_frac, max_frac = 0.3, 0.7
    perturbation = PerturbationSpec(
        id="p-barge",
        barge_in=BargeInSpec(prob=1.0, min_frac=min_frac, max_frac=max_frac),
        seed=5,
    )
    result, spec, _ = await run_trial(tmp_path, perturbation=perturbation, seed=11)

    # trial still completes, task still done
    assert result.end_reason == "goal_resolved"
    assert result.task_completion == 1

    events = read_jsonl(Path(spec.artifacts_dir) / "bus_events.jsonl")
    interrupted = [e for e in events if e["type"] == "interrupted"]
    # every audio-carrying agent turn (3 in the script) is barged into
    assert len(interrupted) == 3
    for e in interrupted:
        assert set(e) >= {"played_ms", "unplayed_ms"}
        # interruption fraction within [min_frac, max_frac] of the utterance
        # (slack: 20 ms clock steps + 10 ms policy poll + jitter-buffer start)
        assert min_frac * AGENT_UTTERANCE_MS - 60 <= e["played_ms"]
        assert e["played_ms"] <= max_frac * AGENT_UTTERANCE_MS + 60
        assert e["played_ms"] + e["unplayed_ms"] <= AGENT_UTTERANCE_MS + 1

    # agent WAV recorded as-played: flush markers pinned for every barge-in
    m = json.loads((Path(spec.artifacts_dir) / "manifest.json").read_text())
    assert len(m["channels"]["agent"]["markers"]) == 3

    # no clean agent_speech_end for the interrupted turns
    assert not [e for e in events if e["type"] == "agent_speech_end"]

    # the next user turn starts immediately after the barge-in: no persona
    # gap (persona-standard would wait 300-600 ms after agent speech end)
    starts = [e for e in events if e["type"] == "user_speech_start"]
    assert len(starts) == 3
    followed = 0
    for cut in interrupted:
        gaps = [
            s["timestamp_ms"] - cut["timestamp_ms"]
            for s in starts
            if s["timestamp_ms"] >= cut["timestamp_ms"]
        ]
        if not gaps:
            continue  # the goodbye turn's barge-in: the call ends after it
        followed += 1
        gap = min(gaps)
        assert gap <= 150, f"barge-in was followed by a persona-style gap ({gap} ms)"
    assert followed == 2  # every non-final barge-in led straight into a user turn


async def test_barge_in_prob_zero_never_interrupts(tmp_path: Path) -> None:
    perturbation = PerturbationSpec(
        id="p-nobarge", barge_in=BargeInSpec(prob=0.0, min_frac=0.3, max_frac=0.7), seed=5
    )
    result, spec, _ = await run_trial(tmp_path, perturbation=perturbation)
    assert result.end_reason == "goal_resolved"
    events = read_jsonl(Path(spec.artifacts_dir) / "bus_events.jsonl")
    assert not [e for e in events if e["type"] == "interrupted"]
    assert sum(1 for e in events if e["type"] == "agent_speech_end") == 3


async def test_barge_in_seeded_determinism(tmp_path: Path) -> None:
    perturbation = PerturbationSpec(
        id="p-det", barge_in=BargeInSpec(prob=0.5, min_frac=0.3, max_frac=0.7), seed=1
    )
    cut_times = []
    for run_dir in ("a", "b"):
        _, spec, _ = await run_trial(
            tmp_path / run_dir, perturbation=perturbation, seed=13, trial_id=f"t-{run_dir}"
        )
        events = read_jsonl(Path(spec.artifacts_dir) / "bus_events.jsonl")
        cut_times.append([round(e["played_ms"]) for e in events if e["type"] == "interrupted"])
    assert cut_times[0] == cut_times[1]


# ----------------------------------------------------- accent + behavior axes


async def test_accent_directive_selects_voice_profile(tmp_path: Path) -> None:
    tts = ProfileRecordingTts()
    perturbation = PerturbationSpec(id="p-accent", accent="en-accent-fr")
    result, _, _ = await run_trial(tmp_path, perturbation=perturbation, tts=tts)
    assert result.end_reason == "goal_resolved"
    assert tts.profiles and set(tts.profiles) == {"en-accent-fr"}


async def test_explicit_tts_profile_beats_accent_directive(tmp_path: Path) -> None:
    tts = ProfileRecordingTts()
    perturbation = PerturbationSpec(id="p-accent2", accent="en-accent-fr")
    await run_trial(tmp_path, perturbation=perturbation, tts=tts, tts_profile_name="en-neutral-m")
    assert set(tts.profiles) == {"en-neutral-m"}


async def test_behavior_directive_overrides_persona(tmp_path: Path) -> None:
    # behavior="impatient" -> persona override with patience lifted from the
    # id -> the registry's impatient voice style (spec persona would map to
    # the neutral default).
    tts = ProfileRecordingTts()
    perturbation = PerturbationSpec(id="p-behavior", behavior="impatient")
    result, spec, _ = await run_trial(tmp_path, perturbation=perturbation, tts=tts)
    assert result.end_reason == "goal_resolved"
    assert set(tts.profiles) == {"impatient"}

    # impatient persona gaps are 150-300 ms: every user turn after a clean
    # agent speech end starts within ~300 ms (default persona: 300-600 ms).
    events = read_jsonl(Path(spec.artifacts_dir) / "bus_events.jsonl")
    ends = [e["timestamp_ms"] for e in events if e["type"] == "agent_speech_end"]
    starts = [e["timestamp_ms"] for e in events if e["type"] == "user_speech_start"]
    followups = [min(s - end for s in starts if s >= end) for end in ends[:-1]]
    assert followups and all(gap <= 300 + 25 for gap in followups)


# ----------------------------------------------------------- perturbed smoke


def write_bed(path: Path) -> Path:
    rng = np.random.default_rng(21)
    pcm = (rng.standard_normal(16_000) * 4000).astype(np.int16).tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16_000)
        w.writeframes(pcm)
    return path


async def test_perturbed_e2e_smoke_noise_plus_mulaw(tmp_path: Path) -> None:
    bed = write_bed(tmp_path / "bed.wav")
    perturbation = PerturbationSpec(
        id="p-noisy-line",
        noise=NoiseSpec(bed=str(bed), snr_db=10.0),
        degradation=DegradationSpec(mulaw_8k=True),
        seed=2,
    )

    clean_result, clean_spec, _ = await run_trial(tmp_path / "clean", trial_id="t-clean")
    noisy_result, noisy_spec, _ = await run_trial(
        tmp_path / "noisy", perturbation=perturbation, trial_id="t-noisy"
    )

    # perturbed trial completes end to end exactly like the clean one
    assert noisy_result.end_reason == "goal_resolved"
    assert noisy_result.task_completion == 1

    # noise present: the user channel (what the model heard) carries more
    # energy overall, and — the sharper signature — its noise FLOOR (quietest
    # 20% of 20 ms frames: keeper "silence") sits at bed level instead of 0.
    clean_rms = wav_rms(Path(clean_result.artifacts["user_wav"]))
    noisy_rms = wav_rms(Path(noisy_result.artifacts["user_wav"]))
    assert noisy_rms > clean_rms, (clean_rms, noisy_rms)
    assert wav_noise_floor(Path(clean_result.artifacts["user_wav"])) < 10.0
    assert wav_noise_floor(Path(noisy_result.artifacts["user_wav"])) > 300.0

    # events well-formed: monotone timestamps, full turn structure
    events = read_jsonl(Path(noisy_spec.artifacts_dir) / "bus_events.jsonl")
    stamps = [e["timestamp_ms"] for e in events]
    assert stamps == sorted(stamps)
    assert sum(1 for e in events if e["type"] == "user_speech_start") == 3
    assert sum(1 for e in events if e["type"] == "agent_speech_end") == 3
    assert clean_spec.artifacts_dir != noisy_spec.artifacts_dir


async def test_keeper_silence_carries_the_noise_bed(tmp_path: Path) -> None:
    """§11.2: the bed must ride through user silence — keeper chunks pass the
    same stateful chain, so no all-zero frames reach the session."""
    bed = write_bed(tmp_path / "bed.wav")
    perturbation = PerturbationSpec(
        id="p-noise-only", noise=NoiseSpec(bed=str(bed), snr_db=10.0), seed=2
    )
    clock = VirtualClock()
    spec = make_spec(tmp_path, perturbation=perturbation)
    session = scripted_airline_session()
    result = await drive_to_completion(
        TrialWorker().run(
            spec,
            live_client=FakeLiveClient(sessions=[session]),
            genai_client=happy_brain(),
            toolset=airline_toolset(),
            tts_adapter=FakeTtsAdapter(),
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )
    assert result.end_reason == "goal_resolved"
    audio_chunks = [k["audio"].data for k in session.realtime_inputs if "audio" in k]
    assert audio_chunks
    zero_chunks = [c for c in audio_chunks if set(c) == {0}]
    assert not zero_chunks, "keeper silence bypassed the noise bed"
