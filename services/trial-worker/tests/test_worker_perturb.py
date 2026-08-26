"""Phase-11 worker wiring: barge-in, accent/behavior directives, perturbed E2E.

Mirrors ``test_worker.py`` (VirtualClock + fully faked network surfaces) and
reuses its helpers/fakes directly.
"""

from __future__ import annotations

import json
import random
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trial_worker.worker as worker_mod
from audiobus.downlink import EchoStage as RealEchoStage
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
from trial_worker.simulator.perception import PerceptionFilter, degrade_transcript
from trial_worker.worker import BARGE_IN_MAX_OVERLAP_MS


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


async def test_barge_in_prob_one_interrupts_within_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pin the SCRIPTED slot's bounds independently of the optional
    # spontaneous policy hook.
    monkeypatch.setattr(worker_mod, "_maybe_spontaneous_fraction", lambda _p, _ms: None)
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

    # Committed-overlap provenance: the legacy TTS path must record the same
    # simulator_barge_in_trigger the native path emits, between speech onset
    # and the cut, so the drill-down can classify a server_yield in the
    # double-talk window as a caller barge-in instead of a model yield.
    triggers = [e for e in events if e["type"] == "simulator_barge_in_trigger"]
    assert triggers, "legacy barge-in emitted no simulator_barge_in_trigger event"
    assert us["timestamp_ms"] <= triggers[0]["timestamp_ms"] <= cut["timestamp_ms"], (
        f"trigger at {triggers[0]['timestamp_ms']:.1f} ms must lie between speech "
        f"onset ({us['timestamp_ms']:.1f}) and the cut ({cut['timestamp_ms']:.1f})"
    )


async def test_barge_in_prob_zero_never_interrupts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Scripted prob=0 must contribute NO interruptions; the spontaneous
    # D-BARGEIN slot is stubbed off so this pins exactly that guarantee.
    monkeypatch.setattr(worker_mod, "_maybe_spontaneous_fraction", lambda _p, _ms: None)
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


async def test_behavior_directive_overrides_persona(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # behavior="impatient" -> persona override with patience lifted from the
    # id -> the registry's impatient voice style (spec persona would map to
    # the neutral default).
    monkeypatch.setattr(worker_mod, "_maybe_spontaneous_fraction", lambda _p, _ms: None)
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


async def test_perturbed_e2e_smoke_noise_plus_mulaw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # canonical turn structure: neutralize the default-on D-BARGEIN slot
    monkeypatch.setattr(worker_mod, "_maybe_spontaneous_fraction", lambda _p, _ms: None)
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
    # floor above the old 10.0 threshold; W1's post-noise floor-adaptive AGC
    # attenuates bed-only frames somewhat, so ≥200 keeps the invariant
    # (noisy floor ≫ clean floor) without pinning pre-W1 levels.
    assert wav_noise_floor(Path(clean_result.artifacts["user_wav"])) < 100.0
    assert wav_noise_floor(Path(noisy_result.artifacts["user_wav"])) > 200.0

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


# ============================================================= W4 additions ===


# ------------------------------------------------------- perception filter


def _long_text(n: int = 120) -> str:
    """Deterministic text of n UNIQUE tokens (numbers + letter-words)."""
    words = []
    for i in range(n):
        if i % 3 == 0:
            words.append(str(1000 + i))
        else:
            words.append(f"wrd{i}x{chr(97 + i % 26)}")
    return " ".join(words)


def _corruption_score(original: str, degraded: str) -> int:
    """Count corrupted tokens: unintelligible markers, garbled (unknown)
    tokens, and dropped words — alignment-shift immune."""
    in_tokens = original.split()
    in_counts = Counter(in_tokens)
    out_tokens = degraded.split()
    changed = sum(1 for t in out_tokens if t == "[unintelligible]" or t not in in_counts)
    missing = max(0, len(in_tokens) - (len(out_tokens) - changed))
    return changed + missing


def test_perception_inactive_at_or_above_15db_and_without_noise() -> None:
    text = "please confirm the code QF7HK2 for me now"
    for snr in (None, 15.0, 20.0, 100.0):
        f = PerceptionFilter(snr, seed=7)
        assert not f.active
        assert f.degrade(text) == text
        assert degrade_transcript(text, snr, 7) == text
    # empty input stays empty; threshold boundary is exclusive below 15
    assert degrade_transcript("", 0.0, 7) == ""
    assert PerceptionFilter(14.999, 7).active


def test_perception_active_below_threshold_changes_text() -> None:
    text = _long_text(60)
    out = degrade_transcript(text, 10.0, 11)
    assert out != text
    assert PerceptionFilter(10.0, 11).active


def test_perception_deterministic_pure_function_of_inputs() -> None:
    text = _long_text(80)
    once = degrade_transcript(text, 4.0, seed=11)
    assert once == degrade_transcript(text, 4.0, seed=11)
    assert once == PerceptionFilter(4.0, 11).degrade(text)
    assert once != text
    variants = {degrade_transcript(text, 4.0, seed=s) for s in range(8)}
    assert len(variants) > 1, "different seeds should corrupt differently"


def test_perception_severity_monotonic() -> None:
    """Corruption grows as SNR falls (fixed-draw design ⇒ strict superset).

    At 14.9 dB severity is ~0.007 so zero corrupted tokens is a legitimate
    outcome; monotonicity of the score is the invariant under test."""
    text = _long_text()
    snrs = [14.9, 12.0, 10.0, 8.0, 6.0, 4.0, 2.0, 0.0, -20.0]
    scores = [_corruption_score(text, degrade_transcript(text, s, 5)) for s in snrs]
    assert scores == sorted(scores), scores
    assert scores[-1] > 20  # heavily corrupted at -20 dB


def test_perception_never_empty_and_preserves_length_ballpark() -> None:
    for word in ("Hi", "Yes", "QF7HK2", "a"):
        out = degrade_transcript(word, -50.0, 3)
        assert out.strip(), f"empty degradation for {word!r}"
    text = _long_text()
    for snr in (5.0, 0.0, -30.0):
        out = degrade_transcript(text, snr, 21)
        ratio = len(out) / len(text)
        assert 0.5 <= ratio <= 2.0, f"length ballpark broken at {snr} dB: {ratio}"


def test_perception_unintelligible_marker_present_at_low_snr() -> None:
    out = degrade_transcript(_long_text(), 0.0, 42)
    assert "[unintelligible]" in out
    # digits get swapped to other digits at severity 1 somewhere
    assert any(t.isdigit() and t not in set(_long_text().split()) for t in out.split())


# --------------------------------------------- D-MISHEAR transcript handoff


RAW_AGENT_T1 = "Sure, I can help with that. Can I get your confirmation code and last name?"
RAW_AGENT_T2 = (
    "You're verified and rebooked on flight FL200 at 15:40; a confirmation email is on its way."
)


async def _run_mishear_trial(
    tmp_path: Path,
    *,
    subdir: str,
    caller_mishears: bool,
    monkeypatch: pytest.MonkeyPatch | None = None,
) -> tuple[Any, list[str]]:
    if monkeypatch is not None:
        # canonical 3-handoff flow: neutralize the default-on D-BARGEIN slot
        monkeypatch.setattr(worker_mod, "_maybe_spontaneous_fraction", lambda _p, _ms: None)
    bed = write_bed(tmp_path / "bed.wav")
    perturbation = PerturbationSpec(
        id="p-mishear", noise=NoiseSpec(bed=str(bed), snr_db=3.0), seed=9
    )
    brain = FakeBrainClient(
        [
            brain_response("Hi, I need to rebook my booking QF7HK2 from FL100 to FL200 please."),
            brain_response("Sure. The code is Q F 7 H K 2, and my last name is Nakamura."),
            brain_response("That's perfect, thank you so much. Goodbye!", "goal_resolved"),
        ]
    )
    clock = VirtualClock()
    spec = make_spec(
        tmp_path / subdir,
        perturbation=perturbation,
        trial_id=f"t-{subdir}",
        seed=7,
        caller_mishears=caller_mishears,
    )
    result = await drive_to_completion(
        TrialWorker().run(
            spec,
            live_client=FakeLiveClient(sessions=[scripted_airline_session()]),
            genai_client=brain,
            toolset=airline_toolset(),
            tts_adapter=FakeTtsAdapter(),
            clock=clock,
            db_ignore_fields=AIRLINE_IGNORE_FIELDS,
        ),
        clock,
    )
    heard = [call[-1]["parts"][0]["text"] for call in brain.calls]
    return result, heard


async def test_caller_mishears_degrades_brain_input_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-MISHEAR: under noise the brain reads a DEGRADED transcript while the
    emitted intent events keep the original texts; trial still completes."""
    result, heard = await _run_mishear_trial(
        tmp_path, subdir="mishear-on", caller_mishears=True, monkeypatch=monkeypatch
    )
    assert result.end_reason == "goal_resolved"
    assert result.task_completion == 1
    assert len(heard) == 3
    # opening call carries W3's scene-note context, not an agent transcript
    assert heard[0] not in ("", RAW_AGENT_T1, RAW_AGENT_T2)
    # both real handoffs (~28 words at severity 0.8) almost surely corrupted
    assert any(h != raw for h, raw in zip(heard[1:], (RAW_AGENT_T1, RAW_AGENT_T2), strict=False)), (
        heard
    )

    events = read_jsonl(Path(result.artifacts["bus_events"]))
    speech = [e for e in events if e["type"] == "user_speech"]
    assert speech[0]["text"].startswith("Hi, I need to rebook"), "intent truth must survive"
    assert [e["turn"] for e in speech] == [1, 2, 3]


async def test_caller_mishears_off_passes_clean_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """caller_mishears=False (or clean conditions): exact transcripts reach the brain."""
    result, heard = await _run_mishear_trial(
        tmp_path, subdir="mishear-off", caller_mishears=False, monkeypatch=monkeypatch
    )
    assert result.end_reason == "goal_resolved"
    assert len(heard) == 3
    assert heard[0] not in ("", RAW_AGENT_T1, RAW_AGENT_T2)  # W3 scene note
    assert heard[1:] == [RAW_AGENT_T1, RAW_AGENT_T2]


# ----------------------------------------------------- D-ECHO stage wiring


async def test_clean_cell_does_not_construct_acoustic_echo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ForbiddenEchoStage(RealEchoStage):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("clean cell constructed the acoustic-echo perturbation")

    monkeypatch.setattr(worker_mod, "EchoStage", ForbiddenEchoStage)
    result, _, _ = await run_trial(tmp_path, seed=7)
    assert result.end_reason == "goal_resolved"


async def test_echo_stage_appended_and_fed_on_quantum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EchoStage(seed=spec.seed) is appended to chain_and_directives' chain
    and fed every played agent quantum resampled 24k→16k."""
    # full playout of all 3 agent turns: neutralize the D-BARGEIN slot
    monkeypatch.setattr(worker_mod, "_maybe_spontaneous_fraction", lambda _p, _ms: None)

    class SpyEchoStage(RealEchoStage):
        built: list[SpyEchoStage] = []

        def __init__(self, sample_rate: int = 16_000, seed: int = 0) -> None:
            self.seed_arg = seed
            self.pushed_lens: list[int] = []
            SpyEchoStage.built.append(self)
            super().__init__(sample_rate=sample_rate, seed=seed)

        def push_agent(self, pcm: bytes) -> None:
            self.pushed_lens.append(len(pcm))
            super().push_agent(pcm)

    chains: list[Any] = []
    real_cad = worker_mod.chain_and_directives

    def spying_chain_and_directives(spec: Any, **kwargs: Any) -> Any:
        chain, directives = real_cad(spec, **kwargs)
        chains.append(chain)
        return chain, directives

    monkeypatch.setattr(worker_mod, "EchoStage", SpyEchoStage)
    monkeypatch.setattr(worker_mod, "chain_and_directives", spying_chain_and_directives)

    result, spec, _ = await run_trial(
        tmp_path,
        perturbation=PerturbationSpec(id="echo-handset-28db", acoustic_echo=True),
        seed=7,
    )
    assert result.end_reason == "goal_resolved"

    assert len(SpyEchoStage.built) == 1
    echo = SpyEchoStage.built[0]
    assert echo.seed_arg == 7
    assert any(stage is echo for stage in chains[0].stages), "echo stage must be in the chain"
    assert echo.pushed_lens and all(n > 0 for n in echo.pushed_lens)

    # 3 agent turns x 800 ms @24 kHz resampled to 16 kHz ≈ 2/3 of the bytes
    agent_bytes = 3 * len(sine_pcm(AGENT_UTTERANCE_MS, SAMPLE_RATE_AGENT))
    assert sum(echo.pushed_lens) == pytest.approx(agent_bytes * 2 / 3, rel=0.02)


# ------------------------------------------- D-BARGEIN spontaneous merge unit


def test_clean_cells_have_no_implicit_spontaneous_barge_in_probability() -> None:
    assert worker_mod.SPONTANEOUS_BARGE_IN_PROB_DEFAULT == 0.0
    assert worker_mod.SPONTANEOUS_BARGE_IN_PROB_IMPATIENT == 0.0


def test_merge_interrupt_fractions_min_rule() -> None:
    merge = worker_mod._merge_interrupt_fractions
    assert merge(None, None) is None
    assert merge(0.4, None) == 0.4
    assert merge(None, 0.25) == 0.25
    assert merge(0.5, 0.25) == 0.25  # earliest wins
    assert merge(0.2, 0.7) == 0.2


def test_maybe_spontaneous_fraction_stubbed_policy() -> None:
    class StubPolicy:
        def __init__(self) -> None:
            self.seen: list[float] = []

        def maybe_spontaneous_fraction(self, utterance_ms: float) -> float | None:
            self.seen.append(utterance_ms)
            return 0.3 if utterance_ms >= 1000.0 else None

    class LegacyPolicy:
        pass  # pre-W3 policy without the slot

    policy = StubPolicy()
    assert worker_mod._maybe_spontaneous_fraction(policy, 1500.0) == 0.3
    assert worker_mod._maybe_spontaneous_fraction(policy, 500.0) is None
    assert policy.seen == [1500.0, 500.0]
    assert worker_mod._maybe_spontaneous_fraction(LegacyPolicy(), 1500.0) is None


def test_merged_hook_takes_earliest_with_stubbed_policy() -> None:
    class StubPolicy:
        def maybe_spontaneous_fraction(self, _ms: float) -> float | None:
            return 0.2

    class LegacyPolicy:
        pass

    scripted_draws = iter([0.5, 0.5, None])
    hook = worker_mod._merged_barge_in_hook(
        lambda: next(scripted_draws),
        lambda: StubPolicy(),
        lambda: 1234.0,
    )
    assert hook() == 0.2  # min(scripted 0.5, spontaneous 0.2)
    assert hook() == 0.2  # min(scripted 0.5, spontaneous 0.2)
    assert hook() == 0.2  # spontaneous alone (scripted draw was None)
    # legacy policy (no slot): scripted fraction passes through untouched
    legacy_hook = worker_mod._merged_barge_in_hook(lambda: 0.6, lambda: LegacyPolicy(), lambda: 0.0)
    assert legacy_hook() == 0.6
    # no scripted hook at all: pure spontaneous path
    pure_hook = worker_mod._merged_barge_in_hook(None, lambda: StubPolicy(), lambda: 1.0)
    assert pure_hook() == 0.2


def test_scripted_barge_in_honors_per_call_cap() -> None:
    hook = worker_mod._barge_in_hook(
        BargeInSpec(prob=1.0, min_frac=0.4, max_frac=0.4, max_per_call=1),
        trial_seed=9,
    )
    assert hook is not None
    assert hook() == 0.4
    assert hook() is None
    assert hook() is None


# ================================================== v0.10: F1 + B1 coupling ===


def test_noise_severity_computation() -> None:
    """F1 contract: severity = clamp((15 - snr_db) / 15, 0, 1); None → 0."""
    severity = worker_mod._noise_severity
    assert severity(None) == 0.0  # no noise axis at all
    assert severity(15.0) == 0.0  # ramp head: clean
    assert severity(20.0) == 0.0  # clamps above the ramp
    assert severity(7.5) == pytest.approx(0.5)  # midpoint
    assert severity(12.0) == pytest.approx(0.2)
    assert severity(3.0) == pytest.approx(0.8)
    assert severity(0.0) == 1.0  # ramp foot
    assert severity(-5.0) == 1.0  # clamps below the ramp
    # monotone non-decreasing as the SNR drops across the whole domain
    snrs = [30.0, 20.0, 15.0, 10.0, 6.0, 3.0, 0.0, -3.0]
    scores = [severity(s) for s in snrs]
    assert all(a <= b for a, b in zip(scores, scores[1:], strict=False))


def test_persona_disfluency_factor_from_presets(monkeypatch: pytest.MonkeyPatch) -> None:
    """G2 presets multiply the humanize dose when the persona id carries the
    preset id (exact or embedded literal); dict OR attr preset shapes work;
    no match / empty registry → neutral 1.0."""
    from types import SimpleNamespace

    monkeypatch.setattr(
        worker_mod,
        "PERSONA_BEHAVIOR_PRESETS",
        {
            "aggressive-impatient": SimpleNamespace(disfluency_intensity=1.5),
            "elderly-slow": {"disfluency_intensity": 0.8},
        },
    )
    factor = worker_mod._persona_disfluency_factor
    assert factor("aggressive-impatient") == 1.5
    assert factor("persona-aggressive-impatient") == 1.5  # embedded literal
    assert factor("elderly-slow") == 0.8
    assert factor("persona-standard") == 1.0  # no preset matches
    assert factor(None) == 1.0
    monkeypatch.setattr(worker_mod, "PERSONA_BEHAVIOR_PRESETS", {})
    assert factor("aggressive-impatient") == 1.0  # presets not landed mid-flight


async def test_f1_humanize_intensity_scales_with_noise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1 wiring: under noise the humanize call gets the severity-scaled
    intensity (and acoustic_cues=True once the disfluency sibling lands)."""
    import inspect

    from trial_worker.simulator.disfluency import humanize as real_humanize

    captured: list[dict[str, Any]] = []

    def stub_humanize(text: str, rng: random.Random, **kwargs: Any) -> str:
        captured.append(dict(kwargs))
        return text

    monkeypatch.setattr(worker_mod, "humanize", stub_humanize)

    bed = write_bed(tmp_path / "bed.wav")
    perturbation = PerturbationSpec(
        id="p-f1-loud", noise=NoiseSpec(bed=str(bed), snr_db=0.0), seed=2
    )
    result, _spec, _ = await run_trial(tmp_path, perturbation=perturbation)
    assert result.end_reason == "goal_resolved"
    assert captured, "expected at least one humanize call"
    # severity(snr=0)=1.0 → intensity min(1+1, 2.5) × factor(persona-standard)=1.0
    assert all(k["intensity"] == pytest.approx(2.0) for k in captured), captured
    if "acoustic_cues" in inspect.signature(real_humanize).parameters:
        assert all(k.get("acoustic_cues") is True for k in captured)


async def test_f1_humanize_intensity_clean_without_noise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a noise axis severity is 0 → the default dose (intensity 1.0)."""
    captured: list[dict[str, Any]] = []

    def stub_humanize(text: str, rng: random.Random, **kwargs: Any) -> str:
        captured.append(dict(kwargs))
        return text

    monkeypatch.setattr(worker_mod, "humanize", stub_humanize)
    result, _spec, _ = await run_trial(tmp_path)
    assert result.end_reason == "goal_resolved"
    assert captured
    assert all(k["intensity"] == pytest.approx(1.0) for k in captured), captured


async def test_variant_rotation_per_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B1: every turn's synthesis consults variant_for_trial with a DISTINCT
    per-turn seed (trial_seed * 1000 + prepare ordinal); profile identity and
    precedence are untouched."""
    monkeypatch.setattr(  # keep the §7.1 turn structure canonical
        worker_mod, "_maybe_spontaneous_fraction", lambda _p, _ms: None
    )
    from trial_worker.tts.registry import VoiceRegistry

    calls: list[tuple[str, int]] = []

    class RecordingRegistry(VoiceRegistry):
        def variant_for_trial(self, profile: Any, seed: int) -> Any:
            calls.append((profile.name, seed))
            return super().variant_for_trial(profile, seed)

    monkeypatch.setattr(worker_mod, "VoiceRegistry", RecordingRegistry)
    tts = ProfileRecordingTts()
    result, _spec, _ = await run_trial(tmp_path, tts=tts, tts_profile_name="en-accent-fr", seed=11)
    assert result.end_reason == "goal_resolved"
    assert len(tts.synthesized) == 3
    # one rotation per prepared utterance: seeds trial*1000 + {0, 1, 2}
    assert [seed for _, seed in calls] == [11_000, 11_001, 11_002]
    assert {name for name, _ in calls} == {"en-accent-fr"}, (
        "rotation must jitter style, never swap the resolved profile identity"
    )
    # different turns actually received different variants
    styles = [p.style_prompt for p in tts.full_profiles]
    assert len(set(styles)) >= 2, f"expected rotating variants, got: {styles}"


async def test_lombard_composes_over_variant_rotation(tmp_path: Path) -> None:
    """§11.2 × B1 ordering: the Lombard effort text composes AFTER the
    per-turn variant selection, so every rotated style keeps BOTH the accent
    paraphrase AND the loud-place instruction."""
    bed = write_bed(tmp_path / "bed.wav")
    perturbation = PerturbationSpec(
        id="p-lombard-variant", noise=NoiseSpec(bed=str(bed), snr_db=5.0), seed=2
    )
    tts = ProfileRecordingTts()
    await run_trial(tmp_path, perturbation=perturbation, tts=tts, tts_profile_name="en-accent-fr")
    assert tts.full_profiles, "expected at least one synthesis call"
    for profile in tts.full_profiles:
        prompt = (profile.style_prompt or "").lower()
        assert "louder" in prompt, f"Lombard effort missing: {profile.style_prompt!r}"
        assert "french accent" in prompt, (
            f"variant paraphrase lost under Lombard composition: {profile.style_prompt!r}"
        )
