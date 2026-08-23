"""Phase 1 exit criterion (task 1.7): cross-module integration + replay.

Drives a miniature trial entirely on the VirtualClock:
  user turn   — 48 kHz source → resample → chain → Pacer → "sent" + user WAV
  agent turn  — 1000 ms fed to PlayoutQueue, barged-in at ~400 ms → flush
Then proves the recorded artifacts REPLAY to the same timeline: WAV durations,
manifest, and bus_events.jsonl all agree with each other.
"""

from __future__ import annotations

import asyncio
import json
import wave
from pathlib import Path

import numpy as np
from audiobus import (
    CHUNK_MS_DEFAULT,
    SAMPLE_RATE_AGENT,
    SAMPLE_RATE_USER,
    GainStage,
    Pacer,
    PerturbationChain,
    PlayoutQueue,
    TrialRecorder,
    VirtualClock,
    pcm_duration_ms,
    resample_to_16k,
)
from audiobus.downlink import make_downlink_renderer
from eval_schemas import BusEvent

QUANTUM_MS = CHUNK_MS_DEFAULT  # playout accounting granularity


class CaptureStage:
    """Chain head that remembers each pre-chain chunk (the D-DRY tap)."""

    def __init__(self) -> None:
        self.last: bytes = b""

    def transform(self, chunk: bytes) -> bytes:
        self.last = chunk
        return chunk

    def reset(self) -> None:
        pass


def sine_pcm(duration_ms: float, rate: int, freq: float = 440.0, amp: float = 0.3) -> bytes:
    n = int(rate * duration_ms / 1000)
    t = np.arange(n) / rate
    return (np.sin(2 * np.pi * freq * t) * amp * 32767).astype("<i2").tobytes()


async def settle() -> None:
    for _ in range(50):
        await asyncio.sleep(0)


async def drive_until(clock: VirtualClock, task: asyncio.Task, step_ms: float = 5.0) -> None:
    for _ in range(10_000):
        await settle()
        if task.done():
            return
        clock.advance(step_ms)
    raise AssertionError("task did not complete while driving the clock")


async def test_mini_trial_records_replayable_timeline(tmp_path: Path) -> None:
    clock = VirtualClock()
    rec = TrialRecorder(tmp_path / "trial", clock, downlink_transform=make_downlink_renderer(123))

    # --- user turn: 200 ms @ 48 kHz source, resampled, -6 dB chain, paced ---
    source = sine_pcm(200, 48_000)
    pcm16k = resample_to_16k(source, 48_000)
    assert abs(pcm_duration_ms(pcm16k, SAMPLE_RATE_USER) - 200) < 1

    capture = CaptureStage()

    async def send(chunk: bytes) -> None:
        rec.record_user_dry(capture.last)  # pre-chain uplink (D-DRY)
        rec.user.write(chunk)  # post-perturbation, exactly what the model would hear

    pacer = Pacer(
        clock=clock,
        sink=rec.events,
        send=send,
        chain=PerturbationChain([capture, GainStage(-6.0)]),
        chunk_ms=CHUNK_MS_DEFAULT,
    )
    pace_task = asyncio.ensure_future(pacer.pace(pcm16k, turn_index=1))
    await drive_until(clock, pace_task)
    await pace_task

    # --- agent turn: 1000 ms fed instantly, user barges in at ~400 ms ---
    playout = PlayoutQueue(clock=clock, sink=rec.events, sample_rate=SAMPLE_RATE_AGENT)
    playout_task = playout.start()
    agent_pcm = sine_pcm(1000, SAMPLE_RATE_AGENT, freq=330.0)
    playout.feed(agent_pcm, turn_hint=1)
    await settle()
    for _ in range(80):  # advance 400 ms in 5 ms steps
        clock.advance(5)
        await settle()
    cut = playout.flush()
    assert cut is not None
    # record the agent channel (raw + caller-heard rendering) as played, then
    # mark the flush point on both timelines
    played_bytes = int(cut["played_ms"] / 1000 * SAMPLE_RATE_AGENT) * 2
    played_bytes -= played_bytes % 2
    rec.record_agent(agent_pcm[:played_bytes], start_ms=0.0)
    rec.record_agent_flush()
    await playout.aclose()
    if not playout_task.done():
        playout_task.cancel()

    rec.close()

    # --- replay verification: three artifacts, one timeline ---
    events = [
        BusEvent.model_validate_json(line)
        for line in (tmp_path / "trial" / "bus_events.jsonl").read_text().splitlines()
    ]
    by_type: dict[str, list[BusEvent]] = {}
    for e in events:
        by_type.setdefault(e.type, []).append(e)

    # timestamps monotone on the single clock
    stamps = [e.timestamp_ms for e in events]
    assert stamps == sorted(stamps)

    # user side: events vs WAV
    (us,) = by_type["user_speech_start"]
    (ue,) = by_type["user_speech_end"]
    with wave.open(str(tmp_path / "trial" / "user.wav")) as w:
        user_wav_ms = w.getnframes() / w.getframerate() * 1000
        assert w.getframerate() == SAMPLE_RATE_USER
    # continuous stream spans full timeline (580 ms)
    assert abs(user_wav_ms - 580) < 5
    # pacer span: last chunk *send* starts at 180ms; audio content is 200ms
    assert ue.timestamp_ms - us.timestamp_ms >= 200 - CHUNK_MS_DEFAULT - 1

    # agent side: interrupted event vs WAV vs manifest marker
    (intr,) = by_type["interrupted"]
    played = intr.model_dump().get("played_ms")
    unplayed = intr.model_dump().get("unplayed_ms")
    assert played is not None and unplayed is not None
    assert abs(played + unplayed - 1000) <= QUANTUM_MS
    assert abs(played - 400) <= QUANTUM_MS
    with wave.open(str(tmp_path / "trial" / "agent.wav")) as w:
        agent_wav_ms = w.getnframes() / w.getframerate() * 1000
        assert w.getframerate() == SAMPLE_RATE_AGENT
    # continuous stream spans full timeline (580 ms)
    assert abs(agent_wav_ms - 580) < 5

    # manifest agrees with both channels and the event count
    manifest = json.loads((tmp_path / "trial" / "manifest.json").read_text())
    assert abs(manifest["channels"]["user"]["duration_ms"] - user_wav_ms) < 0.5
    assert abs(manifest["channels"]["agent"]["duration_ms"] - agent_wav_ms) < 0.5
    assert manifest["events"]["count"] == len(events)
    agent_markers = manifest["channels"]["agent"]["markers"]
    assert any(label == "flush" for _, label in agent_markers)

    # chain actually ran: first 200ms of user WAV is ~ -6 dB of the resampled source
    with wave.open(str(tmp_path / "trial" / "user.wav")) as w:
        recorded = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    src = np.frombuffer(pcm16k, dtype="<i2")
    user_speech_samples = int(200 * SAMPLE_RATE_USER / 1000)
    recorded_speech = recorded[:user_speech_samples]
    ratio = (
        np.abs(recorded_speech.astype(np.float64)).mean() / np.abs(src.astype(np.float64)).mean()
    )
    assert 0.45 < ratio < 0.55  # -6 dB ≈ 0.501

    # --- v0.9.0 artifact set: format_version 3, agent_heard + user_dry (W2) ---
    assert manifest["format_version"] == 3
    assert (
        manifest["channels"]["agent_heard"]["markers"] == (manifest["channels"]["agent"]["markers"])
    )
    with wave.open(str(tmp_path / "trial" / "agent_heard.wav")) as w:
        assert w.getframerate() == SAMPLE_RATE_AGENT
        heard_ms = w.getnframes() / w.getframerate() * 1000
        heard = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    assert abs(heard_ms - agent_wav_ms) < 5
    played_src = np.frombuffer(agent_pcm[:played_bytes], dtype="<i2")
    heard_played = heard[: played_src.size]
    assert not np.array_equal(heard_played, played_src)  # rendering actually applied
    heard_ratio = (
        np.abs(heard_played.astype(np.float64)).mean()
        / np.abs(played_src.astype(np.float64)).mean()
    )
    # earpiece −6 dB (band skirt at 330 Hz included) on an in-band tone
    assert 0.35 < heard_ratio < 0.60
    with wave.open(str(tmp_path / "trial" / "user_dry.wav")) as w:
        assert w.getframerate() == SAMPLE_RATE_USER
        dry_ms = w.getnframes() / w.getframerate() * 1000
        dry = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    assert abs(dry_ms - user_wav_ms) < 5
    # dry channel is the PRE-chain truth: untouched source level, unlike user.wav
    dry_speech = dry[:user_speech_samples]
    dry_ratio = np.abs(dry_speech.astype(np.float64)).mean() / np.abs(src.astype(np.float64)).mean()
    assert 0.97 < dry_ratio < 1.03
