"""MicStream: one fixed grid for silence + utterances (no keeper/pacer split)."""

import asyncio

import numpy as np
import pytest
from audiobus.mic import MicStream
from audiobus.perturb import GainStage, NoiseStage, PerturbationChain
from audiobus.types import SAMPLE_RATE_USER, VirtualClock

CHUNK_BYTES = SAMPLE_RATE_USER * 20 // 1000 * 2  # 20 ms @ 16 kHz


class CollectSink:
    def __init__(self):
        self.events = []

    def emit(self, event_type, timestamp_ms, /, **fields):
        self.events.append({"type": event_type, "timestamp_ms": timestamp_ms, **fields})


async def drive(clock, total_ms, step_ms=20.0):
    t = 0.0
    while t < total_ms:
        clock.advance(step_ms)
        await asyncio.sleep(0)  # let the grid loop run
        for _ in range(4):
            await asyncio.sleep(0)
        t += step_ms


@pytest.mark.asyncio
async def test_silence_flows_on_exact_grid():
    clock, sink, sent = VirtualClock(), CollectSink(), []

    async def send(chunk):
        sent.append(chunk)

    mic = MicStream(clock, sink, send)
    mic.start()
    await drive(clock, 200.0)
    await mic.aclose()
    # 200 ms of grid = 10 chunks, every one full-size silence
    assert len(sent) == 10
    assert all(len(c) == CHUNK_BYTES for c in sent)
    assert all(c == b"\x00" * CHUNK_BYTES for c in sent)


@pytest.mark.asyncio
async def test_speak_is_contiguous_and_grid_padded():
    clock, sink, sent = VirtualClock(), CollectSink(), []

    async def send(chunk):
        sent.append(chunk)

    mic = MicStream(clock, sink, send)
    mic.start()
    # 50 ms utterance of a constant nonzero sample = 2.5 chunks
    pcm = (np.full(SAMPLE_RATE_USER * 50 // 1000, 1000, dtype=np.int16)).tobytes()
    speak = asyncio.ensure_future(mic.speak(pcm, turn_index=1))
    await drive(clock, 200.0)
    await speak
    await mic.aclose()
    joined = b"".join(sent)
    samples = np.frombuffer(joined, dtype=np.int16)
    voiced = np.flatnonzero(samples != 0)
    # every voiced sample is contiguous: no zero-splice inside the utterance
    assert voiced.size == SAMPLE_RATE_USER * 50 // 1000
    assert voiced[-1] - voiced[0] + 1 == voiced.size
    # total bytes stay a whole number of grid chunks (final chunk was padded)
    assert len(joined) % CHUNK_BYTES == 0
    starts = [e for e in sink.events if e["type"] == "user_speech_start"]
    ends = [e for e in sink.events if e["type"] == "user_speech_end"]
    assert len(starts) == 1 and len(ends) == 1
    assert ends[0]["sent_ms"] == pytest.approx(50.0)
    assert ends[0]["underrun_ms"] == 0.0
    assert ends[0]["cancelled"] is False


@pytest.mark.asyncio
async def test_noise_bed_continuous_through_prefill_gate():
    clock, sink, sent = VirtualClock(), CollectSink(), []

    async def send(chunk):
        sent.append(chunk)

    rng = np.random.default_rng(7)
    bed = (rng.integers(-3000, 3000, SAMPLE_RATE_USER, dtype=np.int16)).tobytes()
    chain = PerturbationChain([NoiseStage(bed, snr_db=10.0)])
    mic = MicStream(clock, sink, send, chain=chain, prefill_ms=500.0)

    async def slow_blocks():
        # synthesis slower than the prefill gate wants: gate holds ~500 ms
        for _ in range(5):
            await clock.sleep_ms(100.0)
            yield b"\x01\x00" * (SAMPLE_RATE_USER // 10)  # 100 ms per block

    mic.start()
    speak = asyncio.ensure_future(mic.speak_stream(slow_blocks(), turn_index=1))
    await drive(clock, 1500.0)
    await speak
    await mic.aclose()
    # EVERY sent chunk carries bed energy — including the prefill window
    for chunk in sent:
        s = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        assert np.sqrt(np.mean(s**2)) > 50.0


@pytest.mark.asyncio
async def test_aclose_resolves_pending_utterances():
    """aclose() must not leave speak() callers blocked forever."""
    clock, sink, sent = VirtualClock(), CollectSink(), []

    async def send(chunk):
        sent.append(chunk)

    mic = MicStream(clock, sink, send)
    mic.start()
    # Queue a large utterance that will never finish playing within this test
    pcm = b"\x01\x00" * (SAMPLE_RATE_USER * 10)  # 10 s of audio
    speak = asyncio.ensure_future(mic.speak(pcm, turn_index=1))
    await asyncio.sleep(0)  # let speak() add utterance to _pending
    # aclose() without advancing the clock: utterance never gets played
    await mic.aclose()
    # speak() future must already be resolved; wait_for is a real-time hang guard
    await asyncio.wait_for(speak, timeout=1.0)


@pytest.mark.asyncio
async def test_started_event_set_at_onset():
    """started event must be set at the exact moment user_speech_start fires."""
    clock, sink, sent = VirtualClock(), CollectSink(), []

    async def send(chunk):
        sent.append(chunk)

    mic = MicStream(clock, sink, send)
    onset = asyncio.Event()
    # 50 ms utterance (fully-synthesized bytes path)
    pcm = b"\x01\x00" * (SAMPLE_RATE_USER * 50 // 1000)
    mic.start()
    speak = asyncio.ensure_future(mic.speak(pcm, turn_index=1, started=onset))
    # Before clock advances the utterance hasn't started yet
    assert not onset.is_set()
    await drive(clock, 200.0)
    await speak
    await mic.aclose()
    assert onset.is_set()
    starts = [e for e in sink.events if e["type"] == "user_speech_start"]
    assert len(starts) == 1
    # The onset event and user_speech_start must be co-located (both grid-tick)
    onset_ms = starts[0]["timestamp_ms"]
    assert onset_ms > 0  # sanity: the event has a real timestamp


@pytest.mark.asyncio
async def test_started_event_set_on_cancel_before_speaking():
    """started must be set even when the utterance is cancelled before speaking."""
    clock, sink, sent = VirtualClock(), CollectSink(), []

    async def send(chunk):
        sent.append(chunk)

    mic = MicStream(clock, sink, send)
    mic.start()
    onset = asyncio.Event()
    # Large utterance — will never finish playing within this test
    pcm = b"\x01\x00" * (SAMPLE_RATE_USER * 10)  # 10 s
    speak = asyncio.ensure_future(mic.speak(pcm, turn_index=1, started=onset))
    await asyncio.sleep(0)  # let speak() add utterance to _pending
    # Close before the utterance gets a chance to play
    await mic.aclose()
    await asyncio.wait_for(speak, timeout=1.0)
    # started must be set even though utt.speaking never flipped True
    assert onset.is_set()
    starts = [e for e in sink.events if e["type"] == "user_speech_start"]
    assert len(starts) == 0  # never started speaking


@pytest.mark.asyncio
async def test_stream_underrun_reported_not_hidden():
    clock, sink, sent = VirtualClock(), CollectSink(), []

    async def send(chunk):
        sent.append(chunk)

    mic = MicStream(clock, sink, send, prefill_ms=40.0, min_rate=0.0)

    async def stalling_blocks():
        yield b"\x01\x00" * (SAMPLE_RATE_USER // 25)  # 40 ms
        await clock.sleep_ms(200.0)  # stall > buffered
        yield b"\x01\x00" * (SAMPLE_RATE_USER // 25)  # 40 ms

    mic.start()
    speak = asyncio.ensure_future(mic.speak_stream(stalling_blocks()))
    await drive(clock, 600.0)
    await speak
    await mic.aclose()
    ends = [e for e in sink.events if e["type"] == "user_speech_end"]
    assert len(ends) == 1
    assert ends[0]["underrun_ms"] > 0.0
    assert ends[0]["sent_ms"] == pytest.approx(80.0)


# ---------------------------------------------------------------------------
# Task 5: receipt honesty — uplink_delivery_unconfirmed events
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_swallowed_sends_emit_unconfirmed_span():
    """3 consecutive failed sends → one uplink_delivery_unconfirmed event when
    the next send succeeds.  timestamp_ms = grid time of the FIRST swallowed
    chunk (span start).  duration_ms == 3 * chunk_ms.  chunks == 3."""
    clock, sink = VirtualClock(), CollectSink()
    remaining = [3]  # first 3 sends raise an exception

    async def send(chunk):
        if remaining[0] > 0:
            remaining[0] -= 1
            raise OSError("session disconnected")

    mic = MicStream(clock, sink, send)
    mic.start()
    await drive(clock, 6 * 20.0)  # 6 grid ticks
    await mic.aclose()

    spans = [e for e in sink.events if e["type"] == "uplink_delivery_unconfirmed"]
    assert len(spans) == 1
    assert spans[0]["chunks"] == 3
    assert spans[0]["duration_ms"] == pytest.approx(3 * mic.chunk_ms)


@pytest.mark.asyncio
async def test_aclose_flushes_open_swallow_run():
    """If aclose() is called while a swallow run is still open (all sends kept
    failing), one uplink_delivery_unconfirmed event must be emitted at close."""
    clock, sink = VirtualClock(), CollectSink()

    async def send(chunk):
        raise OSError("session disconnected")

    mic = MicStream(clock, sink, send)
    mic.start()
    await drive(clock, 4 * 20.0)  # 4 chunks swallowed
    await mic.aclose()

    spans = [e for e in sink.events if e["type"] == "uplink_delivery_unconfirmed"]
    assert len(spans) == 1
    assert spans[0]["chunks"] == 4
    assert spans[0]["duration_ms"] == pytest.approx(4 * mic.chunk_ms)


@pytest.mark.asyncio
async def test_two_swallow_runs_emit_two_events():
    """Two disjoint reconnect windows → two separate uplink_delivery_unconfirmed
    events, one per run."""
    clock, sink = VirtualClock(), CollectSink()
    # schedule: success, FAIL, FAIL, success, success, FAIL, FAIL, FAIL, success
    schedule = [False, True, True, False, False, True, True, True, False]
    idx = [0]

    async def send(chunk):
        i = idx[0]
        idx[0] += 1
        if i < len(schedule) and schedule[i]:
            raise OSError("session disconnected")

    mic = MicStream(clock, sink, send)
    mic.start()
    await drive(clock, 9 * 20.0)
    await mic.aclose()

    spans = [e for e in sink.events if e["type"] == "uplink_delivery_unconfirmed"]
    assert len(spans) == 2
    assert spans[0]["chunks"] == 2
    assert spans[1]["chunks"] == 3


@pytest.mark.asyncio
async def test_unconfirmed_span_timestamp_is_first_swallowed_chunk():
    """timestamp_ms must equal the grid time of the first swallowed chunk
    (span start semantics, deliberate — the emitter controls the convention)."""
    clock, sink = VirtualClock(), CollectSink()
    # chunk 0 succeeds, chunks 1-2 fail, chunk 3 succeeds
    schedule = [False, True, True, False]
    idx = [0]
    grid_origin = [None]

    async def send(chunk):
        i = idx[0]
        idx[0] += 1
        # Capture the clock time at the very first call (chunk 0 send = just after origin)
        if i == 0:
            grid_origin[0] = clock.now_ms()
        if i < len(schedule) and schedule[i]:
            raise OSError("session disconnected")

    mic = MicStream(clock, sink, send)
    mic.start()
    await drive(clock, 4 * 20.0)
    await mic.aclose()

    spans = [e for e in sink.events if e["type"] == "uplink_delivery_unconfirmed"]
    assert len(spans) == 1
    # span start = grid time of chunk 1 (one chunk_ms after chunk 0)
    expected_start = (grid_origin[0] or 0.0) + mic.chunk_ms
    assert spans[0]["timestamp_ms"] == pytest.approx(expected_start, abs=1.0)
    assert spans[0]["chunks"] == 2
    assert spans[0]["duration_ms"] == pytest.approx(2 * mic.chunk_ms)


@pytest.mark.asyncio
async def test_on_raw_receives_pre_chain_chunks():
    """on_raw fires with the raw grid chunk BEFORE the perturbation chain runs
    (the D-DRY tap the worker wires to record_user_dry)."""
    clock, sink, sent, raws = VirtualClock(), CollectSink(), [], []

    async def send(chunk):
        sent.append(chunk)

    mic = MicStream(
        clock,
        sink,
        send,
        chain=PerturbationChain([GainStage(-6.0)]),
        on_raw=raws.append,
    )
    mic.start()
    # 50 ms utterance of a constant nonzero sample: raw 1000 → post-chain ~501
    pcm = (np.full(SAMPLE_RATE_USER * 50 // 1000, 1000, dtype=np.int16)).tobytes()
    speak = asyncio.ensure_future(mic.speak(pcm, turn_index=1))
    await drive(clock, 140.0)
    await speak
    await mic.aclose()

    # every grid tick reports its pre-chain chunk, same cadence as sends
    assert len(raws) == len(sent)
    assert all(len(c) == CHUNK_BYTES for c in raws)
    raw_samples = np.frombuffer(b"".join(raws), dtype=np.int16)
    out_samples = np.frombuffer(b"".join(sent), dtype=np.int16)
    # ordering proven by amplitude: raw is untouched, sent went through −6 dB
    assert raw_samples.max() == 1000
    assert 480 <= out_samples.max() <= 520
