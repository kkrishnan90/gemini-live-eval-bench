"""Deterministic tests for the uphill resampler, chunker, and pacer."""

import asyncio

import numpy as np
import pytest
from audiobus.perturb import GainStage, PerturbationChain
from audiobus.types import ListSink, VirtualClock
from audiobus.uplink import Pacer, StreamingResampler16k, chunk_pcm, resample_to_16k

# ---------------------------------------------------------------- resampler


def _sine_pcm(rate: int, duration_ms: int, freq: float = 440.0, amp: float = 10_000) -> bytes:
    n = rate * duration_ms // 1000
    t = np.arange(n) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.int16).tobytes()


def test_resample_48k_to_16k_length_is_one_third():
    pcm = _sine_pcm(48_000, 100)  # 4800 samples
    out = resample_to_16k(pcm, 48_000)
    assert len(out) % 2 == 0
    assert len(out) // 2 == 1600  # exactly 1/3


def test_resample_16k_passthrough():
    pcm = _sine_pcm(16_000, 100)
    assert resample_to_16k(pcm, 16_000) is pcm


def test_resample_8k_upsample_doubles_length():
    pcm = _sine_pcm(8_000, 100)  # 800 samples
    out = resample_to_16k(pcm, 8_000)
    assert len(out) % 2 == 0
    assert len(out) // 2 == 1600


def test_resample_44100_even_bytes():
    pcm = _sine_pcm(44_100, 100)
    out = resample_to_16k(pcm, 44_100)
    assert len(out) % 2 == 0
    assert len(out) // 2 == 1600  # 4410 * 160/441


def test_resample_preserves_amplitude():
    pcm = _sine_pcm(48_000, 200, amp=10_000)
    out = np.frombuffer(resample_to_16k(pcm, 48_000), dtype=np.int16)
    interior = out[len(out) // 4 : -len(out) // 4]  # skip filter edge effects
    assert np.abs(interior).max() == pytest.approx(10_000, rel=0.03)


def test_resample_rejects_odd_length_and_bad_rate():
    with pytest.raises(ValueError):
        resample_to_16k(b"\x00\x00\x00", 48_000)
    with pytest.raises(ValueError):
        resample_to_16k(b"\x00\x00", 0)


def test_resample_empty_is_empty():
    assert resample_to_16k(b"", 48_000) == b""


def test_streaming_resampler_matches_one_batch_across_arbitrary_packets():
    rng = np.random.default_rng(20260823)
    pcm = rng.integers(-24_000, 24_001, 24_000 * 3, dtype=np.int16).tobytes()
    converter = StreamingResampler16k(24_000)
    blocks: list[bytes] = []
    # Deliberately irregular even byte counts model arbitrary SDK packet sizes.
    offsets = [0, 958, 4_800, 5_442, 17_280, 31_998, 72_000, len(pcm)]
    for start, end in zip(offsets, offsets[1:], strict=False):
        blocks.append(converter.push(pcm[start:end]))
    blocks.append(converter.flush())
    assert b"".join(blocks) == resample_to_16k(pcm, 24_000)


def test_streaming_resampler_short_turn_flushes_without_truncation():
    pcm = np.arange(480, dtype=np.int16).tobytes()  # 20 ms at 24 kHz
    converter = StreamingResampler16k(24_000)
    assert converter.push(pcm) == b""  # shorter than the safety guard
    assert converter.flush() == resample_to_16k(pcm, 24_000)
    assert converter.flush() == b""


# ------------------------------------------------------------------ chunker


def test_chunk_1000ms_into_50_chunks():
    pcm = bytes(16_000 * 2)  # 1000 ms at 16 kHz
    chunks = list(chunk_pcm(pcm, chunk_ms=20))
    assert len(chunks) == 50
    assert all(len(c) == 640 for c in chunks)
    assert b"".join(chunks) == pcm


def test_chunk_partial_tail():
    pcm = bytes(640 * 3 + 100)
    chunks = list(chunk_pcm(pcm, chunk_ms=20))
    assert [len(c) for c in chunks] == [640, 640, 640, 100]


def test_chunk_rejects_out_of_range_chunk_ms():
    with pytest.raises(ValueError):
        list(chunk_pcm(bytes(640), chunk_ms=10))
    with pytest.raises(ValueError):
        list(chunk_pcm(bytes(640), chunk_ms=50))


# -------------------------------------------------------------------- pacer


def _pcm_ms(duration_ms: int) -> bytes:
    return bytes(16_000 * duration_ms // 1000 * 2)


class SendStub:
    """Records (virtual timestamp, chunk) per send."""

    def __init__(self, clock: VirtualClock) -> None:
        self._clock = clock
        self.sent: list[tuple[float, bytes]] = []

    async def __call__(self, chunk: bytes) -> None:
        self.sent.append((self._clock.now_ms(), chunk))


async def _drive(task: asyncio.Task, clock: VirtualClock, step_ms: float = 1.0) -> None:
    """Advance virtual time until the task finishes (or clearly hangs)."""
    for _ in range(20_000):
        for _ in range(10):
            await asyncio.sleep(0)
        if task.done():
            return
        clock.advance(step_ms)
    raise AssertionError("pacer task did not finish under virtual clock")


async def test_pacer_wall_clock_rate_and_events():
    clock, sink = VirtualClock(), ListSink()
    send = SendStub(clock)
    pacer = Pacer(clock, sink, send, chain=None, chunk_ms=20)

    task = asyncio.create_task(pacer.pace(_pcm_ms(200), turn_index=3))
    await _drive(task, clock)

    assert len(send.sent) == 10
    t0 = send.sent[0][0]
    for i, (ts, chunk) in enumerate(send.sent):
        assert len(chunk) == 640
        assert ts >= t0 + i * 20  # chunk i never early
    span = send.sent[-1][0] - t0
    assert 180 <= span <= 200

    start, end = sink.events
    assert start["type"] == "user_speech_start"
    assert start["timestamp_ms"] == pytest.approx(t0)
    assert start["turn_index"] == 3
    assert start["duration_ms"] == pytest.approx(200)
    assert end["type"] == "user_speech_end"
    assert end["cancelled"] is False
    assert end["sent_ms"] == pytest.approx(200)
    assert end["timestamp_ms"] >= t0 + 180


async def test_pacer_applies_chain_per_chunk():
    clock, sink = VirtualClock(), ListSink()
    send = SendStub(clock)
    chain = PerturbationChain([GainStage(-6.0206)])
    pacer = Pacer(clock, sink, send, chain=chain)

    pcm = np.full(16_000 * 40 // 1000, 10_000, dtype=np.int16).tobytes()  # 40 ms
    task = asyncio.create_task(pacer.pace(pcm))
    await _drive(task, clock)

    assert len(send.sent) == 2
    for _, chunk in send.sent:
        vals = np.frombuffer(chunk, dtype=np.int16)
        assert vals.max() == pytest.approx(5_000, rel=0.01)


async def test_pacer_cancellation_emits_end_and_is_reusable():
    clock, sink = VirtualClock(), ListSink()
    send = SendStub(clock)
    pacer = Pacer(clock, sink, send)

    task = asyncio.create_task(pacer.pace(_pcm_ms(200), turn_index=0))
    # Drive until 3 chunks are out, then barge in.
    for _ in range(20_000):
        for _ in range(10):
            await asyncio.sleep(0)
        if len(send.sent) >= 3:
            break
        clock.advance(1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    end = sink.events[-1]
    assert end["type"] == "user_speech_end"
    assert end["cancelled"] is True
    assert end["sent_ms"] == pytest.approx(60)  # 3 x 20 ms

    # Same pacer instance streams the next turn cleanly.
    sink.events.clear()
    send.sent.clear()
    task = asyncio.create_task(pacer.pace(_pcm_ms(60), turn_index=1))
    await _drive(task, clock)
    assert len(send.sent) == 3
    assert [e["type"] for e in sink.events] == ["user_speech_start", "user_speech_end"]
    assert sink.events[-1]["cancelled"] is False


async def test_pacer_empty_input_is_noop():
    clock, sink = VirtualClock(), ListSink()
    send = SendStub(clock)
    pacer = Pacer(clock, sink, send)
    await pacer.pace(b"")
    assert send.sent == []
    assert sink.events == []


def test_pacer_rejects_bad_chunk_ms():
    clock, sink = VirtualClock(), ListSink()
    with pytest.raises(ValueError):
        Pacer(clock, sink, SendStub(clock), chunk_ms=10)


# ------------------------------------------------------------- pace_stream


async def test_pace_stream_completed_stream_matches_pace_semantics():
    """A stream that ends before the prefill gate paces like pace(): all
    audio sent at wall-clock rate, streamed start event, zero underrun."""
    clock, sink = VirtualClock(), ListSink()
    send = SendStub(clock)
    pacer = Pacer(clock, sink, send, chain=None, chunk_ms=20)

    async def blocks():
        yield _pcm_ms(120)
        yield _pcm_ms(80)

    task = asyncio.create_task(pacer.pace_stream(blocks(), turn_index=5))
    await _drive(task, clock)

    assert sum(len(c) for _, c in send.sent) == 200 * 16 * 2  # 200ms @16k int16
    start, end = sink.events
    assert start["type"] == "user_speech_start"
    assert start["streamed"] is True
    assert "duration_ms" not in start
    assert start["turn_index"] == 5
    assert end["type"] == "user_speech_end"
    assert end["cancelled"] is False
    assert end["underrun_ms"] == 0.0
    assert end["sent_ms"] == pytest.approx(200)


async def test_pace_stream_prefill_gate_starts_before_stream_ends():
    """Once >= prefill_ms is buffered (rate gate trivially satisfied under
    virtual time), pacing starts while the stream is still open."""
    clock, sink = VirtualClock(), ListSink()
    send = SendStub(clock)
    pacer = Pacer(clock, sink, send, chain=None, chunk_ms=20)
    release = asyncio.Event()

    async def blocks():
        yield _pcm_ms(300)  # >= prefill
        await release.wait()
        yield _pcm_ms(100)

    task = asyncio.create_task(pacer.pace_stream(blocks(), turn_index=1, prefill_ms=250.0))
    # Drive until the first chunks go out (pacing started mid-stream).
    for _ in range(5_000):
        for _ in range(10):
            await asyncio.sleep(0)
        if len(send.sent) >= 3:
            break
        clock.advance(1.0)
    assert len(send.sent) >= 3, "pacing did not start while the stream was open"
    release.set()
    await _drive(task, clock)
    end = sink.events[-1]
    assert end["sent_ms"] >= 400  # both blocks (+ any underrun silence)


async def test_pace_stream_underrun_fills_silence_and_reports():
    """If synthesis stalls mid-utterance, the uplink stays continuous with
    silence chunks and the end event reports underrun_ms > 0."""
    clock, sink = VirtualClock(), ListSink()
    send = SendStub(clock)
    pacer = Pacer(clock, sink, send, chain=None, chunk_ms=20)

    async def blocks():
        yield _pcm_ms(300)
        await clock.sleep_ms(600)  # stall: 300ms of audio, 600ms of wall time
        yield _pcm_ms(100)

    task = asyncio.create_task(pacer.pace_stream(blocks(), turn_index=2, prefill_ms=250.0))
    await _drive(task, clock)

    end = sink.events[-1]
    assert end["underrun_ms"] > 0
    assert end["sent_ms"] == pytest.approx(400 + end["underrun_ms"])
    # uplink never gapped: consecutive sends are exactly one chunk apart
    stamps = [ts for ts, _ in send.sent]
    assert all(b - a <= 21 for a, b in zip(stamps, stamps[1:], strict=False))
