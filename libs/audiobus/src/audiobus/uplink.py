"""Uphill (user→model) side of the audio bus (spec §7.3, §16 #2).

Pipeline: TTS output → `resample_to_16k` → `chunk_pcm` → perturbation chain →
`Pacer` → `send_realtime_input`. The pacer streams at wall-clock rate in
20–40 ms chunks — never dumping a whole utterance at once — because the
model's semantic VAD and every latency measurement assume real-time arrival.

All timing goes through the injected Clock, so tests drive the pacer
deterministically with VirtualClock.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator

import numpy as np
from scipy.signal import resample_poly

from audiobus.perturb import PerturbationChain
from audiobus.types import (
    BYTES_PER_SAMPLE,
    CHUNK_MS_DEFAULT,
    CHUNK_MS_MAX,
    CHUNK_MS_MIN,
    SAMPLE_RATE_USER,
    Clock,
    EventSink,
    pcm_duration_ms,
)

_INT16_MIN = -32768
_INT16_MAX = 32767

#: LEGACY: Streamed pacing buffer prefill for the old Pacer.pace_stream() path
#: (unused by the worker since tasks 1–7). The worker's MicStream now owns
#: prefill management at MIC_PREFILL_MS=750 in audiobus/mic.py. This constant
#: is kept for backward compatibility but has no effect on real-time uplink.
STREAM_PREFILL_MS = 250.0
#: Minimum observed synthesis rate (audio seconds per wall second) before
#: streamed pacing starts; ≥1 real-time consumption then shrinks the buffer
#: only when the provider actually stalls.
STREAM_MIN_SYNTH_RATE = 1.25

# ``resample_poly`` is zero-phase and needs a small amount of future input at
# the right edge.  Holding 40 ms is deliberately much larger than scipy's
# default FIR support for the rates used by the bench (24 kHz and 48 kHz), so
# a prefix emitted by ``StreamingResampler16k`` cannot change when the next
# provider packet arrives.  MicStream already has a 750 ms synthesis prefill,
# therefore this guard adds no caller-onset latency in the production path.
_STREAM_RESAMPLE_GUARD_SAMPLES = 640


def resample_to_16k(pcm: bytes, src_rate: int) -> bytes:
    """Resample 16-bit LE mono PCM from any source rate to 16 kHz.

    Uses polyphase filtering (`scipy.signal.resample_poly`) with the exact
    rational ratio 16000/src_rate reduced by gcd — no drift, and the
    anti-aliasing filter is built in. Conversion back to int16 rounds and
    clips, so filter overshoot near full scale can never wrap around.
    """
    if src_rate <= 0:
        raise ValueError(f"src_rate must be positive, got {src_rate}")
    if len(pcm) % BYTES_PER_SAMPLE:
        raise ValueError(f"pcm length {len(pcm)} is not a whole number of int16 samples")
    if not pcm or src_rate == SAMPLE_RATE_USER:
        return pcm
    gcd = np.gcd(SAMPLE_RATE_USER, src_rate)
    up = SAMPLE_RATE_USER // gcd
    down = src_rate // gcd
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    resampled = resample_poly(samples, up, down)
    clipped = np.clip(np.rint(resampled), _INT16_MIN, _INT16_MAX)
    return clipped.astype(np.int16).tobytes()


class StreamingResampler16k:
    """Packet-boundary-safe PCM resampling to 16 kHz.

    Live providers split one utterance into arbitrary transport packets.  A
    separate ``resample_poly`` call for every packet resets its FIR at every
    boundary and creates audible clicks/seams.  This class keeps the complete
    input for one activity, re-evaluates the zero-phase resample as packets
    arrive, and emits only the prefix outside the filter's right-edge support.
    :meth:`flush` releases the guarded tail.  The concatenated output is
    bit-identical to one batch :func:`resample_to_16k` call, independent of
    packet sizes.

    Instances are scoped to one utterance/activity and must be flushed before
    reuse.  The modest O(n^2) prefix recomputation is intentional: Live turns
    are short, scipy's polyphase implementation is fast, and exact batch
    equivalence is safer than hand-rolling a phaseful sample-rate converter.
    """

    def __init__(self, src_rate: int, *, guard_samples: int = _STREAM_RESAMPLE_GUARD_SAMPLES):
        if src_rate <= 0:
            raise ValueError(f"src_rate must be positive, got {src_rate}")
        if guard_samples < 0:
            raise ValueError(f"guard_samples must be non-negative, got {guard_samples}")
        self.src_rate = src_rate
        self.guard_samples = guard_samples
        self._input = bytearray()
        self._emitted_samples = 0
        self._flushed = False

    @property
    def input_bytes(self) -> int:
        return len(self._input)

    @property
    def emitted_bytes(self) -> int:
        return self._emitted_samples * BYTES_PER_SAMPLE

    def push(self, pcm: bytes) -> bytes:
        """Append a provider packet and return the newly stable output prefix."""
        if self._flushed:
            raise RuntimeError("cannot push after StreamingResampler16k.flush()")
        if len(pcm) % BYTES_PER_SAMPLE:
            raise ValueError(f"pcm length {len(pcm)} is not a whole number of int16 samples")
        if not pcm:
            return b""
        self._input.extend(pcm)
        return self._stable_output(final=False)

    def flush(self) -> bytes:
        """Return the final guarded tail; repeated calls are a no-op."""
        if self._flushed:
            return b""
        self._flushed = True
        return self._stable_output(final=True)

    def _stable_output(self, *, final: bool) -> bytes:
        output = resample_to_16k(bytes(self._input), self.src_rate)
        total_samples = len(output) // BYTES_PER_SAMPLE
        stable_samples = total_samples if final else max(0, total_samples - self.guard_samples)
        if stable_samples <= self._emitted_samples:
            return b""
        start = self._emitted_samples * BYTES_PER_SAMPLE
        end = stable_samples * BYTES_PER_SAMPLE
        self._emitted_samples = stable_samples
        return output[start:end]


def chunk_pcm(
    pcm: bytes,
    chunk_ms: int = CHUNK_MS_DEFAULT,
    sample_rate: int = SAMPLE_RATE_USER,
) -> Iterator[bytes]:
    """Split PCM into exact `chunk_ms` chunks; the final partial chunk (if
    any) is yielded as-is. `chunk_ms` must be within the spec's 20–40 ms
    uphill window."""
    if not CHUNK_MS_MIN <= chunk_ms <= CHUNK_MS_MAX:
        raise ValueError(f"chunk_ms must be in [{CHUNK_MS_MIN}, {CHUNK_MS_MAX}], got {chunk_ms}")
    chunk_bytes = sample_rate * chunk_ms // 1000 * BYTES_PER_SAMPLE
    for offset in range(0, len(pcm), chunk_bytes):
        yield pcm[offset : offset + chunk_bytes]


class Pacer:
    """Streams a user utterance uphill at wall-clock rate.

    Chunk i is sent no earlier than `start + i * chunk_ms` (the pacer sleeps
    off any deficit via the injected clock; it never dumps). Each chunk is
    folded through the perturbation chain just before sending, so `send`
    receives exactly what the model should hear.

    Cancellation semantics: cooperative, via standard asyncio task
    cancellation. `pace()` holds no state on `self` — everything lives in
    locals — so cancelling the task running `pace()` mid-utterance is safe
    and the same Pacer instance is immediately reusable for the next turn.
    On cancellation, `pace()` emits `user_speech_end` with `cancelled: true`
    and the partial `sent_ms` before re-raising CancelledError. There is no
    separate `cancel()` method: barge-in timing is the caller's job (it owns
    the task), and a second cancellation pathway would just race the first.
    """

    def __init__(
        self,
        clock: Clock,
        sink: EventSink,
        send: Callable[[bytes], Awaitable[None]],
        chain: PerturbationChain | None = None,
        chunk_ms: int = CHUNK_MS_DEFAULT,
    ) -> None:
        if not CHUNK_MS_MIN <= chunk_ms <= CHUNK_MS_MAX:
            raise ValueError(
                f"chunk_ms must be in [{CHUNK_MS_MIN}, {CHUNK_MS_MAX}], got {chunk_ms}"
            )
        self._clock = clock
        self._sink = sink
        self._send = send
        self._chain = chain
        self._chunk_ms = chunk_ms

    async def pace(self, pcm_16k: bytes, *, turn_index: int | None = None) -> None:
        """Send one utterance (16 kHz 16-bit LE mono) at real-time rate.

        Emits `user_speech_start` timestamped at the first chunk send and
        `user_speech_end` after the last (or at cancellation, with
        `cancelled: true` and the partial duration). Empty input is a no-op.
        """
        chunks = list(chunk_pcm(pcm_16k, self._chunk_ms))
        if not chunks:
            return
        extra = {} if turn_index is None else {"turn_index": turn_index}
        sent_ms = 0.0
        start_ms = self._clock.now_ms()
        self._sink.emit(
            "user_speech_start",
            start_ms,
            duration_ms=pcm_duration_ms(pcm_16k, SAMPLE_RATE_USER),
            **extra,
        )
        try:
            for i, chunk in enumerate(chunks):
                deficit = start_ms + i * self._chunk_ms - self._clock.now_ms()
                if deficit > 0:
                    await self._clock.sleep_ms(deficit)
                out = self._chain.transform(chunk) if self._chain is not None else chunk
                await self._send(out)
                sent_ms += pcm_duration_ms(chunk, SAMPLE_RATE_USER)
        except asyncio.CancelledError:
            self._sink.emit(
                "user_speech_end",
                self._clock.now_ms(),
                cancelled=True,
                sent_ms=sent_ms,
                **extra,
            )
            raise
        self._sink.emit(
            "user_speech_end",
            self._clock.now_ms(),
            cancelled=False,
            sent_ms=sent_ms,
            **extra,
        )

    async def pace_stream(
        self,
        blocks: AsyncIterator[bytes],
        *,
        turn_index: int | None = None,
        prefill_ms: float = STREAM_PREFILL_MS,
        min_rate: float = STREAM_MIN_SYNTH_RATE,
    ) -> None:
        """Pace an utterance while it is still being synthesized.

        Starts the uplink once EITHER the stream ended OR at least
        ``prefill_ms`` of audio is buffered AND synthesis has produced audio
        at ≥ ``min_rate``× real time — so in expectation the buffer only
        grows and the utterance never underruns mid-stream. If synthesis
        stalls anyway, silence chunks keep the uplink continuous (the Live
        API's VAD needs an unbroken stream); the underrun is reported as
        ``underrun_ms`` on ``user_speech_end`` rather than hidden.

        Same event contract as :meth:`pace`, except ``user_speech_start``
        carries no ``duration_ms`` (total length is unknown at start) and
        ``streamed: true`` instead.
        """
        buf = bytearray()
        stream_done = False
        stream_error: BaseException | None = None
        fill_start = self._clock.now_ms()

        async def _fill() -> None:
            nonlocal stream_done, stream_error
            try:
                async for block in blocks:
                    buf.extend(block)
            except BaseException as exc:  # surfaced after the paced tail
                stream_error = exc
            finally:
                stream_done = True

        fill_task = asyncio.ensure_future(_fill())
        chunk_bytes = int(SAMPLE_RATE_USER * self._chunk_ms / 1000) * 2
        extra = {} if turn_index is None else {"turn_index": turn_index}
        sent_ms = 0.0
        underrun_ms = 0.0
        started = False
        start_ms = 0.0
        try:
            # Prefill gate.
            while not stream_done:
                buffered_ms = pcm_duration_ms(bytes(buf), SAMPLE_RATE_USER)
                elapsed_ms = max(1.0, self._clock.now_ms() - fill_start)
                if buffered_ms >= prefill_ms and buffered_ms / elapsed_ms >= min_rate:
                    break
                await self._clock.sleep_ms(20.0)
            if stream_error is not None:
                raise stream_error
            if not buf and stream_done:
                return  # empty utterance: no events, same as pace(b"")

            offset = 0
            i = 0
            start_ms = self._clock.now_ms()
            started = True
            self._sink.emit("user_speech_start", start_ms, streamed=True, **extra)
            while True:
                deficit = start_ms + i * self._chunk_ms - self._clock.now_ms()
                if deficit > 0:
                    await self._clock.sleep_ms(deficit)
                if offset + chunk_bytes <= len(buf):
                    chunk = bytes(buf[offset : offset + chunk_bytes])
                    offset += chunk_bytes
                elif stream_done:
                    if offset < len(buf):  # short final chunk
                        chunk = bytes(buf[offset:])
                        offset = len(buf)
                    else:
                        break
                else:
                    # Mid-utterance underrun: keep the uplink continuous.
                    chunk = b"\x00" * chunk_bytes
                    underrun_ms += self._chunk_ms
                out = self._chain.transform(chunk) if self._chain is not None else chunk
                if out:
                    await self._send(out)
                sent_ms += pcm_duration_ms(chunk, SAMPLE_RATE_USER)
                i += 1
            if stream_error is not None:
                raise stream_error
        except asyncio.CancelledError:
            if started:
                self._sink.emit(
                    "user_speech_end",
                    self._clock.now_ms(),
                    cancelled=True,
                    sent_ms=sent_ms,
                    underrun_ms=underrun_ms,
                    **extra,
                )
            raise
        finally:
            if not fill_task.done():
                fill_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await fill_task
        self._sink.emit(
            "user_speech_end",
            self._clock.now_ms(),
            cancelled=False,
            sent_ms=sent_ms,
            underrun_ms=underrun_ms,
            **extra,
        )
