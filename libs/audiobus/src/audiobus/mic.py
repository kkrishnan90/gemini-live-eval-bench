"""Continuous virtual microphone: the single uphill flow (realism v0.8).

One fixed ``chunk_ms`` grid carries EVERYTHING the model hears — silence
between utterances, paced utterances, and the perturbation chain's acoustic
scene all ride the same tick loop. There is no pacer/keeper hand-off, so
there is no hand-off race, no diced noise bed, and no dropout during a
streamed utterance's prefill gate: silence (through the chain) simply keeps
flowing until the utterance is ready.

Grid semantics: chunk n is sent no earlier than ``origin + n*chunk_ms``. If
the event loop falls behind, the loop sends without sleeping until it has
caught up — content (speech or silence) stays contiguous, so a scheduler
stall can never punch a zero-hole mid-word. ``user_speech_start`` and most
other bus events are stamped at grid time and are therefore sample-aligned
with the append-only user WAV by construction. The exception is
``user_speech_end``, which stamps ``clock.now_ms()`` at finish time (the
exact duration is preserved in ``sent_ms``); under ``jitter_ms`` conditions
a held chunk can shift the WAV write position by up to one chunk relative to
the bus timestamp until the chunk is released.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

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

__all__ = ["MIC_MIN_SYNTH_RATE", "MIC_PREFILL_MS", "MicStream"]

#: Streamed utterances start once this much audio is buffered (and synthesis
#: is outpacing real time). Silence keeps flowing on the grid while the gate
#: holds, so a generous margin costs nothing audible — it only protects
#: against mid-word underrun holes.
MIC_PREFILL_MS = 750.0
#: Minimum observed synthesis rate (audio seconds per wall second) before a
#: streamed utterance starts.
MIC_MIN_SYNTH_RATE = 1.25


class _Utterance:
    """One queued caller utterance (bytes or still-streaming)."""

    def __init__(self, *, turn_index: int | None, done: bool, streamed: bool) -> None:
        self.buf = bytearray()
        self.offset = 0
        self.done = done  # all bytes present
        self.streamed = streamed
        self.speaking = False  # prefill gate passed, start event emitted
        self.enqueued_at_ms = 0.0
        self.sent_ms = 0.0
        self.underrun_ms = 0.0
        self.turn_index = turn_index
        self.cancelled = False
        self.error: BaseException | None = None
        self.finished: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.started: asyncio.Event | None = None  # set when speaking flips True (or on cancel)

    @property
    def extra(self) -> dict[str, Any]:
        return {} if self.turn_index is None else {"turn_index": self.turn_index}


def _release_utterance(utt: _Utterance) -> None:
    """Resolve an utterance's futures on early teardown (aclose / drain).

    Sets ``started`` if the utterance never spoke, so any waiter on the
    event (e.g. the worker's onset-anchored barge-in logic) is unblocked.
    """
    if not utt.speaking and utt.started is not None and not utt.started.is_set():
        utt.started.set()
    if not utt.finished.done():
        utt.finished.set_result(None)


class MicStream:
    """See module docstring. All timing via the injected clock."""

    def __init__(
        self,
        clock: Clock,
        sink: EventSink,
        send: Callable[[bytes], Awaitable[None]],
        chain: PerturbationChain | None = None,
        chunk_ms: int = CHUNK_MS_DEFAULT,
        prefill_ms: float = MIC_PREFILL_MS,
        min_rate: float = MIC_MIN_SYNTH_RATE,
        on_raw: Callable[[bytes], None] | None = None,
    ) -> None:
        if not CHUNK_MS_MIN <= chunk_ms <= CHUNK_MS_MAX:
            raise ValueError(
                f"chunk_ms must be in [{CHUNK_MS_MIN}, {CHUNK_MS_MAX}], got {chunk_ms}"
            )
        self._clock = clock
        self._sink = sink
        self._send = send
        self._chain = chain
        self._chunk_ms = float(chunk_ms)
        self._chunk_bytes = SAMPLE_RATE_USER * chunk_ms // 1000 * BYTES_PER_SAMPLE
        self._silence = b"\x00" * self._chunk_bytes
        self._prefill_ms = prefill_ms
        self._min_rate = min_rate
        self._on_raw = on_raw
        self._pending: deque[_Utterance] = deque()
        self._current: _Utterance | None = None
        self._stopped = False
        self._task: asyncio.Task[None] | None = None
        # Task 5: uplink receipt honesty — track consecutive send-swallow runs.
        # _swallow_started_ms is the grid time of the FIRST swallowed chunk
        # (span start, not end — deliberate convention; the emitter controls it).
        self._swallow_started_ms: float | None = None
        self._swallow_chunks: int = 0

    # ------------------------------------------------------------- lifecycle

    @property
    def chunk_ms(self) -> float:
        """Duration of one grid chunk in milliseconds."""
        return self._chunk_ms

    def start(self) -> asyncio.Task[None]:
        self._task = asyncio.ensure_future(self._run())
        return self._task

    async def aclose(self) -> None:
        self._stopped = True
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        # Task 5: if a swallow run is still open at close time, disclose it now
        # so callers are never left without a receipt for the unconfirmed window.
        if self._swallow_started_ms is not None:
            self._sink.emit(
                "uplink_delivery_unconfirmed",
                self._swallow_started_ms,
                duration_ms=self._swallow_chunks * self._chunk_ms,
                chunks=self._swallow_chunks,
            )
            self._swallow_started_ms = None
            self._swallow_chunks = 0
        # Drain in-flight and queued utterances so speak() / speak_stream()
        # callers are never left blocked forever on their utt.finished futures.
        if self._current is not None:
            _release_utterance(self._current)
            self._current = None
        while self._pending:
            utt = self._pending.popleft()
            _release_utterance(utt)

    # ------------------------------------------------------------- speak API

    async def speak(
        self,
        pcm_16k: bytes,
        *,
        turn_index: int | None = None,
        started: asyncio.Event | None = None,
    ) -> None:
        """Queue one fully-synthesized utterance; resolves when spoken.

        If *started* is given it is set at the exact moment the utterance
        begins playing (the same point ``user_speech_start`` is emitted).
        It is also set if the utterance resolves without speaking
        (cancelled / empty / error) so callers never hang.
        """
        if not pcm_16k:
            if started is not None:
                started.set()
            return
        utt = _Utterance(turn_index=turn_index, done=True, streamed=False)
        utt.buf.extend(pcm_16k)
        utt.enqueued_at_ms = self._clock.now_ms()
        utt.started = started
        self._pending.append(utt)
        try:
            await utt.finished
        except asyncio.CancelledError:
            utt.cancelled = True
            raise
        if utt.error is not None:
            raise utt.error

    async def speak_stream(
        self,
        blocks: AsyncIterator[bytes],
        *,
        turn_index: int | None = None,
        started: asyncio.Event | None = None,
    ) -> None:
        """Queue a still-synthesizing utterance; resolves when spoken.

        Silence keeps flowing on the grid while the prefill gate holds, so
        the acoustic scene (noise bed, comfort floor) never drops out.

        If *started* is given it is set at the exact moment the utterance
        begins playing (the same point ``user_speech_start`` is emitted).
        It is also set if the utterance resolves without speaking
        (cancelled / empty / error) so callers never hang.
        """
        utt = _Utterance(turn_index=turn_index, done=False, streamed=True)
        utt.enqueued_at_ms = self._clock.now_ms()
        utt.started = started
        self._pending.append(utt)

        async def _fill() -> None:
            try:
                async for block in blocks:
                    utt.buf.extend(block)
            except BaseException as exc:  # surfaced when the utterance resolves
                utt.error = exc
            finally:
                utt.done = True

        fill_task = asyncio.ensure_future(_fill())
        try:
            await utt.finished
        except asyncio.CancelledError:
            utt.cancelled = True
            raise
        finally:
            if not fill_task.done():
                fill_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await fill_task
        if utt.error is not None:
            raise utt.error

    # -------------------------------------------------------------- grid loop

    async def _run(self) -> None:
        origin_ms = self._clock.now_ms()
        n = 0
        while not self._stopped:
            grid_ms = origin_ms + n * self._chunk_ms
            deficit = grid_ms - self._clock.now_ms()
            if deficit > 0:
                await self._clock.sleep_ms(deficit)
            chunk = self._next_chunk(grid_ms)
            # Pre-chain tap (D-DRY): the worker records user_dry.wav from this
            # — the TTS truth before the acoustic scene is mixed in.
            if chunk and self._on_raw is not None:
                self._on_raw(chunk)
            out = self._chain.transform(chunk) if self._chain is not None else chunk
            if out:
                try:
                    await self._send(out)
                    # First successful send after a swallow run: close the span
                    # and disclose it via uplink_delivery_unconfirmed.
                    if self._swallow_started_ms is not None:
                        self._sink.emit(
                            "uplink_delivery_unconfirmed",
                            self._swallow_started_ms,
                            duration_ms=self._swallow_chunks * self._chunk_ms,
                            chunks=self._swallow_chunks,
                        )
                        self._swallow_started_ms = None
                        self._swallow_chunks = 0
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 — session mid-reconnect:
                    # best-effort send; the recording side is the caller's
                    # responsibility (record before send). The span is disclosed
                    # via uplink_delivery_unconfirmed when connectivity resumes.
                    if self._swallow_started_ms is None:
                        self._swallow_started_ms = grid_ms
                    self._swallow_chunks += 1
            n += 1

    def _next_chunk(self, grid_ms: float) -> bytes:
        utt = self._current
        if utt is None and self._pending:
            utt = self._current = self._pending.popleft()
        if utt is None:
            return self._silence
        if utt.cancelled or (utt.error is not None and not utt.speaking):
            self._finish(utt, grid_ms)
            return self._silence
        if not utt.speaking:
            buffered_ms = pcm_duration_ms(bytes(utt.buf), SAMPLE_RATE_USER)
            elapsed_ms = max(1.0, grid_ms - utt.enqueued_at_ms)
            ready = utt.done or (
                buffered_ms >= self._prefill_ms and buffered_ms / elapsed_ms >= self._min_rate
            )
            if not ready:
                return self._silence
            if utt.done and not utt.buf:
                self._finish(utt, grid_ms)  # empty utterance: no events
                return self._silence
            utt.speaking = True
            if utt.started is not None:
                utt.started.set()
            fields: dict[str, object] = dict(utt.extra)
            if utt.streamed:
                fields["streamed"] = True
            else:
                fields["duration_ms"] = pcm_duration_ms(bytes(utt.buf), SAMPLE_RATE_USER)
            self._sink.emit("user_speech_start", grid_ms, **fields)

        end = utt.offset + self._chunk_bytes
        if len(utt.buf) >= end:
            chunk = bytes(utt.buf[utt.offset : end])
            utt.offset = end
            utt.sent_ms += self._chunk_ms
            if utt.done and utt.offset >= len(utt.buf):
                self._finish(utt, grid_ms + self._chunk_ms)
            return chunk
        if utt.done:
            tail = bytes(utt.buf[utt.offset :])
            utt.offset = len(utt.buf)
            utt.sent_ms += pcm_duration_ms(tail, SAMPLE_RATE_USER)
            self._finish(utt, grid_ms + self._chunk_ms)
            # grid-pad the final partial chunk: the mic keeps its cadence
            return tail + b"\x00" * (self._chunk_bytes - len(tail))
        # Stream still filling but starved mid-utterance: the grid stays
        # continuous; the hole is reported, never hidden.
        utt.underrun_ms += self._chunk_ms
        return self._silence

    def _finish(self, utt: _Utterance, grid_ms: float) -> None:
        if utt.speaking:
            # Stamp at the actual clock position, not the future grid end-time.
            # grid_ms here is grid_ms + chunk_ms (the last sample's theoretical
            # end), but the clock hasn't advanced there yet.  Using clock.now_ms()
            # keeps timestamps monotone with events emitted immediately after
            # mic.speak() returns (brain calls, user_speech intentions, etc.),
            # matching Pacer's original behaviour.  The exact duration is already
            # captured in sent_ms, so no information is lost.
            self._sink.emit(
                "user_speech_end",
                self._clock.now_ms(),
                cancelled=utt.cancelled,
                sent_ms=utt.sent_ms,
                underrun_ms=utt.underrun_ms,
                **utt.extra,
            )
        else:
            # Utterance resolved without ever speaking (cancelled/empty/error).
            # Set the started event so any awaiter is never left hanging.
            if utt.started is not None and not utt.started.is_set():
                utt.started.set()
        if not utt.finished.done():
            utt.finished.set_result(None)
        if self._current is utt:
            self._current = None
