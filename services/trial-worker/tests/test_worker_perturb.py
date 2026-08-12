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
import pytest
from audiobus.types import SAMPLE_RATE_AGENT, VirtualClock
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
    sine_pcm,
)
from trial_worker import TrialWorker
from trial_worker.fakes import (
    FakeFunctionCall,
    FakeLiveClient,
    FakeLiveSession,
    FakeServerMessage,
    FakeSetupComplete,
    FakeToolCall,
    FakeUsageMetadata,
    audio_msg,
    generation_complete_msg,
    output_transcription_msg,
    turn_complete_msg,
)
from trial_worker.worker import BARGE_IN_MAX_OVERLAP_MS, LOMBARD_SNR_DB


class ProfileRecordingTts(FakeTtsAdapter):
    """FakeTtsAdapter that also records which voice profile each turn used."""

    def __init__(self) -> None:
        super().__init__()
        self.profiles: list[str] = []
        self.full_profiles: list[Any] = []

    async def synthesize(self, text: str, profile: Any) -> bytes:
        self.profiles.append(profile.name)
        self.full_profiles.append(profile)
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

    # With AGENT_UTTERANCE_MS (800 ms) < BARGE_IN_MAX_OVERLAP_MS (2000 ms):
    # agent turns 1 and 2c finish naturally before the backstop fires, so the
    # waiter resolves and no flush is issued for those turns (agent_speech_end
    # fires instead). Only agent turn 3's barge-in leads to a flush: end_call
    # fires immediately after the trigger, the speaking block never runs, and
    # the outer cleanup flushes the still-playing queue.
    assert len(interrupted) == 1
    for e in interrupted:
        assert set(e) >= {"played_ms", "unplayed_ms"}
        # turn-3 barge-in fraction within [min_frac, max_frac] of the utterance
        # (slack: 20 ms clock steps + 10 ms policy poll + jitter-buffer start)
        assert min_frac * AGENT_UTTERANCE_MS - 60 <= e["played_ms"]
        assert e["played_ms"] <= max_frac * AGENT_UTTERANCE_MS + 60
        assert e["played_ms"] + e["unplayed_ms"] <= AGENT_UTTERANCE_MS + 1

    # agent WAV: flush marker only for the outer-cleanup cut (turn 3)
    m = json.loads((Path(spec.artifacts_dir) / "manifest.json").read_text())
    assert len(m["channels"]["agent"]["markers"]) == 1

    # agent turns 1 and 2c end naturally (not interrupted)
    ends = [e for e in events if e["type"] == "agent_speech_end"]
    assert len(ends) == 2

    # three user turns; the overlapping ones (turns 2 and 3) start before
    # their corresponding agent turn finishes — genuine double-talk.
    starts = [e for e in events if e["type"] == "user_speech_start"]
    assert len(starts) == 3
    assert starts[1]["timestamp_ms"] < ends[0]["timestamp_ms"], (
        "user turn 2 should start while agent turn 1 is still playing"
    )
    assert starts[2]["timestamp_ms"] < ends[1]["timestamp_ms"], (
        "user turn 3 should start while agent turn 2c is still playing"
    )


async def test_bargein_produces_real_overlap_and_backstop_cut(tmp_path: Path) -> None:
    """§11.4 real double-talk: barge-in starts the caller OVER agent playout;
    the local backstop cuts agent playout BARGE_IN_MAX_OVERLAP_MS after the
    caller started (fake leg never sends a server-side interrupted).

    Uses a 4000 ms first agent turn so the remaining audio at barge-in time
    (at fraction ≤ 0.3) is at least (1 - 0.3) * 4000 = 2800 ms > 2000 ms,
    guaranteeing the backstop fires before the agent utterance ends.
    """
    LONG_AGENT_MS = 4000.0
    long_pcm = sine_pcm(LONG_AGENT_MS, SAMPLE_RATE_AGENT, freq=330.0)
    normal_pcm = sine_pcm(AGENT_UTTERANCE_MS, SAMPLE_RATE_AGENT, freq=330.0)

    def usage_msg() -> FakeServerMessage:
        return FakeServerMessage(
            usage_metadata=FakeUsageMetadata(
                total_token_count=100, prompt_token_count=60, response_token_count=40
            )
        )

    def scripted_long_first_session() -> FakeLiveSession:
        """Airline session with a 4000 ms first turn; remaining turns are normal."""
        turn1 = [
            FakeServerMessage(setup_complete=FakeSetupComplete(session_id="sess-1")),
            audio_msg(long_pcm),
            output_transcription_msg(
                "Sure, I can help with that. Can I get your confirmation code and last name?",
                finished=True,
            ),
            generation_complete_msg(),
            turn_complete_msg(),
            usage_msg(),
        ]
        turn2a = [
            FakeServerMessage(
                tool_call=FakeToolCall(
                    function_calls=[
                        FakeFunctionCall(
                            name="verify_identity",
                            id="fc-1",
                            args={"confirmation_code": "QF7HK2", "last_name": "Nakamura"},
                        )
                    ]
                )
            ),
        ]
        turn2b = [
            FakeServerMessage(
                tool_call=FakeToolCall(
                    function_calls=[
                        FakeFunctionCall(
                            name="rebook_flight",
                            id="fc-2",
                            args={"confirmation_code": "QF7HK2", "new_flight_id": "FL200"},
                        ),
                        FakeFunctionCall(
                            name="send_confirmation",
                            id="fc-3",
                            args={"confirmation_code": "QF7HK2"},
                        ),
                    ]
                )
            ),
        ]
        turn2c = [
            audio_msg(normal_pcm),
            output_transcription_msg(
                "You're verified and rebooked on flight FL200 at 15:40; "
                "a confirmation email is on its way.",
                finished=True,
            ),
            generation_complete_msg(),
            turn_complete_msg(),
            usage_msg(),
        ]
        turn3 = [
            audio_msg(normal_pcm),
            output_transcription_msg("You're welcome. Goodbye!", finished=True),
            generation_complete_msg(),
            turn_complete_msg(),
            usage_msg(),
        ]
        return FakeLiveSession(turns=[turn1, turn2a, turn2b, turn2c, turn3])

    # prob=1.0, max_frac=0.3: even at the maximum fraction the remaining audio
    # is (1 - 0.3) * 4000 = 2800 ms > BARGE_IN_MAX_OVERLAP_MS (2000 ms), so
    # the backstop ALWAYS fires before the first agent utterance ends.
    perturbation = PerturbationSpec(
        id="p-barge-overlap",
        barge_in=BargeInSpec(prob=1.0, min_frac=0.0, max_frac=0.3),
        seed=5,
    )
    clock = VirtualClock()
    spec = make_spec(tmp_path, perturbation=perturbation, seed=11)
    result = await drive_to_completion(
        TrialWorker().run(
            spec,
            live_client=FakeLiveClient(sessions=[scripted_long_first_session()]),
            genai_client=happy_brain(),
            toolset=airline_toolset(),
            tts_adapter=FakeTtsAdapter(),  # bytes path: no prefill gate, crisp timing
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )
    assert result.end_reason == "goal_resolved"

    events = read_jsonl(Path(spec.artifacts_dir) / "bus_events.jsonl")
    starts = [e for e in events if e["type"] == "user_speech_start"]
    interrupted_events = [e for e in events if e["type"] == "interrupted"]

    # At least two user turns (turn 2 is the overlapping one) and at least
    # one interrupted event (the backstop cut for the long first agent turn).
    assert len(starts) >= 2, f"expected ≥2 user_speech_start events, got {len(starts)}"
    assert interrupted_events, "expected ≥1 interrupted event from the backstop"

    # user turn 2 (starts[1]) begins while agent turn 1 is still playing.
    us = starts[1]
    cut = interrupted_events[0]  # backstop cut for agent turn 1
    assert us["timestamp_ms"] < cut["timestamp_ms"], (
        f"user_speech_start ({us['timestamp_ms']} ms) should precede "
        f"interrupted ({cut['timestamp_ms']} ms)"
    )
    # The backstop fires BARGE_IN_MAX_OVERLAP_MS after the caller started.
    # Tolerance ±40 ms accounts for the 20 ms VirtualClock grid granularity.
    assert cut["timestamp_ms"] - us["timestamp_ms"] == pytest.approx(
        BARGE_IN_MAX_OVERLAP_MS, abs=40.0
    ), (
        f"backstop gap {cut['timestamp_ms'] - us['timestamp_ms']:.1f} ms "
        f"should be ≈{BARGE_IN_MAX_OVERLAP_MS} ms (±40 ms)"
    )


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
    # MicChannelStage comfort floor (~−60 dBFS ≈ 28–33 RMS) raises the clean
    # floor above the old 10.0 threshold; 100 leaves headroom below the bed level.
    assert wav_noise_floor(Path(clean_result.artifacts["user_wav"])) < 100.0
    assert wav_noise_floor(Path(noisy_result.artifacts["user_wav"])) > 300.0

    # events well-formed: monotone timestamps, full turn structure
    events = read_jsonl(Path(noisy_spec.artifacts_dir) / "bus_events.jsonl")
    stamps = [e["timestamp_ms"] for e in events]
    assert stamps == sorted(stamps)
    assert sum(1 for e in events if e["type"] == "user_speech_start") == 3
    assert sum(1 for e in events if e["type"] == "agent_speech_end") == 3
    assert clean_spec.artifacts_dir != noisy_spec.artifacts_dir


# ------------------------------------------------------- Lombard effect tests


async def test_lombard_effect_raises_voice_in_loud_noise(tmp_path: Path) -> None:
    """§11.2 Lombard: snr_db ≤ 5 → every synthesized profile has 'louder'."""
    bed = write_bed(tmp_path / "bed.wav")
    perturbation = PerturbationSpec(
        id="p-lombard-loud",
        noise=NoiseSpec(bed=str(bed), snr_db=5.0),
        seed=2,
    )
    tts = ProfileRecordingTts()
    await run_trial(tmp_path, perturbation=perturbation, tts=tts)
    assert tts.full_profiles, "expected at least one synthesis call"
    for profile in tts.full_profiles:
        assert profile.style_prompt is not None, "style_prompt must be set for Lombard SNR"
        assert "louder" in profile.style_prompt.lower(), (
            f"expected 'louder' in style_prompt, got: {profile.style_prompt!r}"
        )


async def test_lombard_no_effect_without_noise(tmp_path: Path) -> None:
    """Without a noise spec the profile style_prompt is unmodified (no Lombard)."""
    tts = ProfileRecordingTts()
    await run_trial(tmp_path, tts=tts)
    assert tts.full_profiles, "expected at least one synthesis call"
    for profile in tts.full_profiles:
        if profile.style_prompt is not None:
            assert "louder" not in profile.style_prompt.lower(), (
                f"unexpected Lombard hint without noise spec: {profile.style_prompt!r}"
            )


async def test_mic_silence_carries_the_noise_bed(tmp_path: Path) -> None:
    """§11.2: the bed must ride through user silence — MicStream chunks pass the
    same stateful chain, so no all-zero windows appear in user.wav."""
    bed = write_bed(tmp_path / "bed.wav")
    perturbation = PerturbationSpec(
        id="p-noise-only", noise=NoiseSpec(bed=str(bed), snr_db=10.0), seed=2
    )
    result, _spec, _ = await run_trial(tmp_path, perturbation=perturbation)
    assert result.end_reason == "goal_resolved"

    user_wav_path = Path(result.artifacts["user_wav"])
    with wave.open(str(user_wav_path)) as w:
        user_wav_frames = w.readframes(w.getnframes())

    frames = np.frombuffer(user_wav_frames, dtype=np.int16).astype(np.float64)
    win = 320  # 20 ms @ 16 kHz
    start = int(0.5 * 16000)  # skip the pre-mic lead fill
    rms = [np.sqrt(np.mean(frames[i : i + win] ** 2)) for i in range(start, len(frames) - win, win)]
    assert min(rms) > 0.25 * np.median(rms)
