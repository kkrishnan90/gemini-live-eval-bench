"""Deterministic tests for the downhill playout clock (spec §7.3).

All timing runs on VirtualClock; the only real awaits are asyncio.sleep(0)
yields so the playout task can react to clock advances. No wall-clock sleeps.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
from audiobus.playout import PlayoutQueue, apply_raised_cosine_decay, raised_cosine_decay
from audiobus.types import SAMPLE_RATE_AGENT, ListSink, VirtualClock

QUANTUM_MS = 20  # PlayoutQueue default accounting granularity


def pcm(ms: float) -> bytes:
    """Silence PCM of the given duration at the agent rate (24 kHz, 16-bit)."""
    return b"\x00" * (2 * int(SAMPLE_RATE_AGENT * ms / 1000))


async def settle(cycles: int = 30) -> None:
    """Yield to the loop so the playout task processes wakeups (no real time)."""
    for _ in range(cycles):
        await asyncio.sleep(0)


async def advance(clock: VirtualClock, ms: float) -> None:
    clock.advance(ms)
    await settle()


def events_of(sink: ListSink, event_type: str) -> list[dict]:
    return [e for e in sink.events if e["type"] == event_type]


@pytest.fixture
def clock() -> VirtualClock:
    return VirtualClock()


@pytest.fixture
def sink() -> ListSink:
    return ListSink()


@pytest.fixture
async def queue(clock: VirtualClock, sink: ListSink):
    q = PlayoutQueue(clock, sink)
    q.start()
    yield q
    await q.aclose()


async def test_burst_arrival_plays_at_real_rate(queue, clock, sink):
    """2000 ms arriving instantly still takes 2000 ms of playout time."""
    queue.feed(pcm(2000), turn_hint="turn-1")
    queue.mark_turn_audio_complete()
    await settle()

    starts = events_of(sink, "agent_speech_start")
    assert len(starts) == 1
    # Depth >= jitter target instantly, so playout starts at the fill point t=0.
    assert starts[0]["timestamp_ms"] == 0.0
    assert starts[0]["turn_hint"] == "turn-1"
    # Playout must NOT finish early: no clock time has passed yet.
    assert events_of(sink, "agent_speech_end") == []
    assert queue.is_playing

    await advance(clock, 2000)

    ends = events_of(sink, "agent_speech_end")
    assert len(ends) == 1
    assert ends[0]["timestamp_ms"] == pytest.approx(2000.0)
    assert ends[0]["duration_ms"] == pytest.approx(2000.0)
    assert ends[0]["starved_ms"] == 0.0
    assert events_of(sink, "underrun") == []
    assert not queue.is_playing
    assert queue.depth_ms == 0.0


async def test_jitter_prefill_gates_playout_start(queue, clock, sink):
    """Playout waits for jitter_target_ms (150) of buffered depth."""
    queue.feed(pcm(100))
    await settle()
    assert events_of(sink, "agent_speech_start") == []
    assert not queue.is_playing
    assert queue.depth_ms == pytest.approx(100.0)

    await advance(clock, 50)  # time passes while below target; still gated
    assert events_of(sink, "agent_speech_start") == []

    queue.feed(pcm(60))  # 160 ms buffered >= 150 ms target
    await settle()
    starts = events_of(sink, "agent_speech_start")
    assert len(starts) == 1
    assert starts[0]["timestamp_ms"] == pytest.approx(50.0)
    assert queue.is_playing


async def test_short_utterance_starts_on_turn_complete(queue, clock, sink):
    """A turn shorter than the jitter target starts once marked complete."""
    queue.feed(pcm(80))
    await settle()
    assert events_of(sink, "agent_speech_start") == []

    queue.mark_turn_audio_complete()
    await settle()
    assert len(events_of(sink, "agent_speech_start")) == 1

    await advance(clock, 80)
    ends = events_of(sink, "agent_speech_end")
    assert len(ends) == 1
    assert ends[0]["timestamp_ms"] == pytest.approx(80.0)
    assert ends[0]["duration_ms"] == pytest.approx(80.0)
    assert ends[0]["starved_ms"] == 0.0


async def test_underrun_pauses_clock_and_is_accounted(queue, clock, sink):
    """Mid-utterance starvation is a bench-health gap, subtracted from agent time."""
    queue.feed(pcm(200))
    await settle()
    assert len(events_of(sink, "agent_speech_start")) == 1  # 200 >= 150 target

    # Play past the buffered audio: starved from t=200 onward.
    await advance(clock, 250)
    assert events_of(sink, "agent_speech_end") == []
    assert queue.is_playing  # still mid-utterance, just starved

    queue.feed(pcm(300))  # refill arrives at t=250
    await settle()
    underruns = events_of(sink, "underrun")
    assert len(underruns) == 1
    assert underruns[0]["timestamp_ms"] == pytest.approx(250.0)
    assert underruns[0]["starved_ms"] == pytest.approx(50.0)

    queue.mark_turn_audio_complete()
    await advance(clock, 300)

    ends = events_of(sink, "agent_speech_end")
    assert len(ends) == 1
    assert ends[0]["duration_ms"] == pytest.approx(500.0)
    assert ends[0]["starved_ms"] == pytest.approx(50.0)
    # Total wall time = play time + starved time; no phantom agent silence.
    start_ts = events_of(sink, "agent_speech_start")[0]["timestamp_ms"]
    assert ends[0]["timestamp_ms"] - start_ts == pytest.approx(
        ends[0]["duration_ms"] + ends[0]["starved_ms"]
    )


async def test_flush_mid_playout_and_reuse(queue, clock, sink):
    """Barge-in: flush stops playout, records played/unplayed, queue reusable."""
    queue.feed(pcm(1000))
    await settle()
    await advance(clock, 400)

    result = queue.flush()
    assert result is not None
    assert result["played_ms"] == pytest.approx(400.0, abs=QUANTUM_MS + 1)
    assert result["unplayed_ms"] == pytest.approx(600.0, abs=QUANTUM_MS + 1)
    interrupted = events_of(sink, "interrupted")
    assert len(interrupted) == 1
    assert interrupted[0]["timestamp_ms"] == pytest.approx(400.0)
    assert interrupted[0]["played_ms"] == result["played_ms"]
    assert interrupted[0]["unplayed_ms"] == result["unplayed_ms"]
    assert not queue.is_playing
    assert queue.depth_ms == 0.0
    assert events_of(sink, "agent_speech_end") == []  # cut turn never "ended"

    # Queue is immediately ready for the next utterance.
    queue.feed(pcm(200), turn_hint="turn-2")
    queue.mark_turn_audio_complete()
    await settle()
    starts = events_of(sink, "agent_speech_start")
    assert len(starts) == 2
    assert starts[1]["timestamp_ms"] == pytest.approx(400.0)
    assert starts[1]["turn_hint"] == "turn-2"

    await advance(clock, 200)
    ends = events_of(sink, "agent_speech_end")
    assert len(ends) == 1
    assert ends[0]["timestamp_ms"] == pytest.approx(600.0)
    assert ends[0]["duration_ms"] == pytest.approx(200.0)


async def test_flush_when_idle_is_noop(queue, sink):
    assert queue.flush() is None
    assert sink.events == []


async def test_event_timestamps_monotone_on_virtual_clock(queue, clock, sink):
    """Every event is stamped on the injected clock, in nondecreasing order."""
    # Utterance 1: with an underrun.
    queue.feed(pcm(200))
    await settle()
    await advance(clock, 260)
    queue.feed(pcm(100))
    await settle()
    queue.mark_turn_audio_complete()
    await advance(clock, 100)
    # Utterance 2: flushed mid-playout.
    await advance(clock, 30)
    queue.feed(pcm(500))
    await settle()
    await advance(clock, 100)
    queue.flush()
    # Utterance 3: plays out clean.
    queue.feed(pcm(160))
    queue.mark_turn_audio_complete()
    await settle()
    await advance(clock, 160)

    types = [e["type"] for e in sink.events]
    assert types.count("agent_speech_start") == 3
    assert types.count("agent_speech_end") == 2
    assert types.count("underrun") == 1
    assert types.count("interrupted") == 1
    timestamps = [e["timestamp_ms"] for e in sink.events]
    assert timestamps == sorted(timestamps)


async def test_on_quantum_not_called_for_flushed_in_flight_quantum(clock, sink):
    """on_quantum must NOT fire for a quantum that was flushed before it played.

    When flush() is called while a quantum is in-flight (sleeping), _sleep_until
    returns False and the playout loop returns without reaching the callback.
    This test pins that invariant so future refactors cannot silently break it.
    """
    seen: list[tuple[int, float]] = []
    queue = PlayoutQueue(clock, sink, on_quantum=lambda p, t: seen.append((len(p), t)))
    queue.start()
    try:
        # Feed 60 ms; mark complete so it starts immediately (below jitter target).
        queue.feed(pcm(60))
        queue.mark_turn_audio_complete()
        await settle()

        # Advance only 10 ms: first quantum (deadline=20 ms) is still in-flight.
        await advance(clock, 10)
        assert queue.is_playing

        # Barge-in: flush while the first quantum has not finished sleeping.
        queue.flush()
        await settle()

        # No quantum ever completed — callback must not have fired.
        assert seen == []
    finally:
        await queue.aclose()


async def test_on_quantum_reports_played_pieces_at_play_head(clock, sink):
    """on_quantum fires once per quantum with (pcm_bytes, quantum_start_ms).

    The callback receives the START play_head (before advancing), so callers
    can record the quantum at the correct wall-clock offset.
    """
    seen: list[tuple[int, float]] = []
    queue = PlayoutQueue(clock, sink, on_quantum=lambda p, t: seen.append((len(p), t)))
    queue.start()
    try:
        # Feed a 60 ms utterance; mark complete so short clip starts immediately.
        queue.feed(pcm(60))
        queue.mark_turn_audio_complete()
        await settle()

        # speech_start fires at t=0 (below jitter target, but turn is complete)
        starts = events_of(sink, "agent_speech_start")
        assert len(starts) == 1
        assert starts[0]["timestamp_ms"] == pytest.approx(0.0)

        # Advance past all 3 quanta (3 × 20 ms = 60 ms).
        await advance(clock, 60)

        # Three 20 ms quanta: 20 ms × 24 000 Hz × 2 B/sample = 960 B each.
        assert [n for n, _ in seen] == [960, 960, 960]
        t0 = seen[0][1]
        assert [t - t0 for _, t in seen] == pytest.approx([0.0, 20.0, 40.0])
    finally:
        await queue.aclose()


# ---------------------------------------------------------------- cause field


async def test_flush_emits_cause(queue, sink):
    """flush(cause=...) propagates the cause value to the interrupted bus event."""
    queue.feed(pcm(100))
    result = queue.flush(cause="bench_deadline")
    assert result is not None
    evt = next(e for e in sink.events if e["type"] == "interrupted")
    assert evt["cause"] == "bench_deadline"


async def test_flush_default_cause_is_unspecified(queue, sink):
    """flush() with no cause arg emits cause='unspecified' on the interrupted event."""
    queue.feed(pcm(100))
    queue.flush()
    evt = next(e for e in sink.events if e["type"] == "interrupted")
    assert evt["cause"] == "unspecified"


# ---------------------------------------------------------------------------
# Phase 2 ACRE: Raised-Cosine Decay on Barge-In Tests
# ---------------------------------------------------------------------------


def test_raised_cosine_decay_shape_and_endpoints():
    """Raised-cosine decay window starts at 1.0, ends smoothly near 0.0, monotonically decreasing."""
    n = 4800  # 200 ms at 24 kHz
    w = raised_cosine_decay(n)
    assert len(w) == n
    # Exact start at 1.0
    assert w[0] == 1.0
    # Symmetric mid-point: w[n/2] = 0.5 * (1 + cos(pi/2)) = 0.5
    assert w[n // 2] == pytest.approx(0.5)
    # Monotonically non-increasing
    assert np.all(np.diff(w) <= 0)
    # End sample near 0
    assert 0.0 <= w[-1] < 0.002
    # Smooth derivative (no sharp step jumps)
    dw = np.abs(np.diff(w))
    assert np.max(dw) < 0.001


def test_apply_raised_cosine_decay_envelope():
    """apply_raised_cosine_decay tapers PCM from full amplitude to 0 without pop clicks."""
    sample_rate = 24_000
    decay_ms = 200.0  # 4800 samples
    # Constant 10000 amplitude audio
    input_samples = np.full(9600, 10000, dtype=np.int16)
    decayed_bytes = apply_raised_cosine_decay(input_samples.tobytes(), sample_rate, decay_ms)
    decayed_samples = np.frombuffer(decayed_bytes, dtype=np.int16)

    assert len(decayed_samples) == 4800
    # Initial sample matches full amplitude
    assert decayed_samples[0] == 10000
    # Mid-sample is halved
    assert decayed_samples[2400] == pytest.approx(5000, abs=10)
    # Tail is near zero
    assert abs(decayed_samples[-1]) <= 20
    # Smooth sample-to-sample transitions throughout
    assert np.max(np.abs(np.diff(decayed_samples))) < 10


async def test_flush_produces_smooth_decay_tail(queue, clock, sink):
    """Queue.flush() saves a smooth raised-cosine decay tail from buffered audio in last_decay_pcm."""
    # Feed 600 ms of high-amplitude sine wave
    sample_rate = SAMPLE_RATE_AGENT
    n = int(600 * sample_rate / 1000)
    t = np.arange(n) / sample_rate
    sine = (np.sin(2 * np.pi * 440.0 * t) * 15000).astype(np.int16)
    queue.feed(sine.tobytes())
    queue.mark_turn_audio_complete()
    await settle()

    # Advance 100 ms (so 500 ms remain in buffer)
    await advance(clock, 100)
    assert queue.is_playing

    # Interruption / barge-in occurs: flush with default 200 ms decay
    res = queue.flush(cause="bench_bargein_backstop")
    assert res is not None
    assert queue.last_decay_pcm is not None

    decay_samples = np.frombuffer(queue.last_decay_pcm, dtype=np.int16)
    expected_decay_len = int(200 * sample_rate / 1000)  # 4800 samples
    assert len(decay_samples) == expected_decay_len

    # The tail of the decay envelope should taper smoothly to zero
    tail = decay_samples[-100:]
    assert np.max(np.abs(tail)) < 500  # Smoothly attenuated compared to 15000


async def test_flush_custom_decay_duration(queue, clock, sink):
    """Queue.flush(decay_ms=...) respects the caller-specified decay duration."""
    sample_rate = SAMPLE_RATE_AGENT
    sine = (np.sin(2 * np.pi * 440.0 * np.arange(24000) / sample_rate) * 10000).astype(np.int16)
    queue.feed(sine.tobytes())
    queue.mark_turn_audio_complete()
    await settle()

    # Flush with 150 ms decay
    queue.flush(decay_ms=150.0)
    assert queue.last_decay_pcm is not None
    decay_samples = np.frombuffer(queue.last_decay_pcm, dtype=np.int16)
    assert len(decay_samples) == int(150 * sample_rate / 1000)  # 3600 samples


def test_apply_raised_cosine_decay_empty_input():
    """apply_raised_cosine_decay handles empty input and zero decay gracefully."""
    assert apply_raised_cosine_decay(b"", 24000, 200.0) == b""
    assert apply_raised_cosine_decay(b"\x00\x01" * 100, 24000, 0.0) == b""

