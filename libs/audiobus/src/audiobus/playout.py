"""Downhill playout: the simulated playback clock (spec §7.3; §16 items 1 and 7).

In a bot-to-bot rig there is no physical speaker, but turn-taking truth lives
at the speaker, not at the socket: model audio arrives in bursts far faster
than real time, and ``turn_complete`` fires at generation time, not playout
time. ``PlayoutQueue`` therefore "plays" agent PCM at exactly ``sample_rate``
against the injected :class:`~audiobus.types.Clock` and emits
``agent_speech_start`` / ``agent_speech_end`` at *playout* times — these
events, never socket arrival, are the timing ground truth for Turn-Taking.

Jitter buffer (spec §16 item 7): a new utterance does not start playing until
buffered depth reaches ``jitter_target_ms`` or the turn's audio is marked
complete, whichever comes first. If the buffer starves mid-utterance while
more audio is still expected, that is an UNDERRUN — a bench-health event, not
agent behavior. The playout position pauses during starvation, an ``underrun``
event is emitted once refill arrives, and the cumulative ``starved_ms`` is
reported on ``agent_speech_end`` so metrics can subtract bench-induced gaps.
No phantom silence is ever attributed to the agent: ``agent_speech_end`` is
stamped at the schedule time the last sample actually finished playing.

Barge-in (spec §16 item 1, Phase 2 ACRE): ``flush()`` stops playout immediately,
applies a smooth raised-cosine decay envelope (150–250 ms) to avoid digital
step-function click/pop transients, discards the queue, and records
``played_ms`` vs ``unplayed_ms`` for the cut turn. ``unplayed_ms`` counts only
audio that reached this queue and was discarded; the true generated-but-never-sent
remainder is unknowable at the bus (the server stops sending on interruption)
and is intentionally out of scope.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

from audiobus.types import (
    BYTES_PER_SAMPLE,
    CHUNK_MS_DEFAULT,
    JITTER_TARGET_MS_DEFAULT,
    SAMPLE_RATE_AGENT,
    Clock,
    EventSink,
    pcm_duration_ms,
)

__all__ = ["PlayoutQueue", "apply_raised_cosine_decay", "raised_cosine_decay"]


def raised_cosine_decay(n_samples: int) -> np.ndarray:
    """Generate a raised-cosine decay window of length n_samples from 1.0 down to 0.0.

    w[n] = 0.5 * (1 + cos(pi * n / N)) for 0 <= n < N
    """
    if n_samples <= 0:
        return np.empty(0, dtype=np.float64)
    n = np.arange(n_samples, dtype=np.float64)
    return 0.5 * (1.0 + np.cos(np.pi * n / n_samples))


def apply_raised_cosine_decay(
    pcm_bytes: bytes,
    sample_rate: int = SAMPLE_RATE_AGENT,
    decay_ms: float = 200.0,
) -> bytes:
    """Apply a smooth raised-cosine decay envelope over the first decay_ms of pcm_bytes.

    Eliminates digital step-function click/pop transients at truncation points.

    Args:
        pcm_bytes: 16-bit LE mono PCM input bytes.
        sample_rate: Audio sample rate in Hz.
        decay_ms: Duration of decay in milliseconds (150-250ms recommended).

    Returns:
        Decayed PCM bytes of length min(len(pcm_bytes), decay_samples * 2).
    """
    if not pcm_bytes or decay_ms <= 0:
        return b""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float64)
    target_decay_samples = int(round(sample_rate * decay_ms / 1000.0))
    n = min(len(samples), target_decay_samples)
    if n <= 0:
        return b""
    window = raised_cosine_decay(n)
    decayed = np.clip(np.rint(samples[:n] * window), -32768, 32767).astype(np.int16)
    return decayed.tobytes()


class PlayoutQueue:
    """Simulated speaker for one downhill (model -> "speaker") direction.

    All timing goes through the injected ``clock`` (never ``time`` /
    ``asyncio.sleep`` directly) and all events through the injected ``sink``,
    so behavior is deterministic under :class:`~audiobus.types.VirtualClock`.

    Utterance lifecycle: an utterance begins at the first :meth:`feed` after
    idle / :meth:`flush` / a completed utterance, and ends either when
    :meth:`mark_turn_audio_complete` has been called and the buffer drains
    (``agent_speech_end``), or at :meth:`flush` (``interrupted``).
    """

    def __init__(
        self,
        clock: Clock,
        sink: EventSink,
        sample_rate: int = SAMPLE_RATE_AGENT,
        jitter_target_ms: float = JITTER_TARGET_MS_DEFAULT,
        speech_end_gap_ms: float = 0.0,
        quantum_ms: float = CHUNK_MS_DEFAULT,
        on_quantum: Callable[[bytes, float], None] | None = None,
        decay_ms: float = 200.0,
    ) -> None:
        """
        Args:
            clock: sole time source for sleeps and event timestamps.
            sink: sole destination for bus events.
            sample_rate: playout rate in Hz (Live API emits 24 kHz downhill).
            jitter_target_ms: buffered depth required before a new utterance
                starts playing (unless the turn is already marked complete).
            speech_end_gap_ms: optional guard gap slept (on the playout clock)
                after ``agent_speech_end`` before the queue goes idle; a floor
                for downstream turn policy. Default 0 (no-op).
            quantum_ms: internal accounting granularity; fed chunks are split
                into quanta this size so ``played_ms`` / ``unplayed_ms`` at
                flush are accurate to within one quantum.
            on_quantum: optional callback invoked once per quantum the moment
                it finishes playing. Signature: ``(pcm_bytes, quantum_start_play_head_ms)``.
                The second argument is the play_head value at the START of the
                quantum (before advancing), so Task 3 can record agent audio at
                the correct wall-clock offset. Called synchronously in the
                playout loop; must not block.
            decay_ms: default duration of the raised-cosine decay envelope in ms
                applied at barge-in flush to eliminate click/pop transients.
        """
        self._clock = clock
        self._sink = sink
        self._sample_rate = sample_rate
        self._jitter_target_ms = jitter_target_ms
        self._speech_end_gap_ms = speech_end_gap_ms
        self._on_quantum = on_quantum
        self._decay_ms = decay_ms
        self._quantum_bytes = max(
            BYTES_PER_SAMPLE, int(sample_rate * quantum_ms / 1000.0) * BYTES_PER_SAMPLE
        )

        self._buffer: deque[bytes] = deque()
        self._buffered_ms = 0.0
        self._played_ms = 0.0
        self._starved_ms = 0.0
        self._utterance_open = False  # audio pending/playing since last end
        self._complete = False  # turn's audio fully arrived
        self._playing = False  # agent_speech_start emitted, no end yet
        self._turn_hint: Any = None
        self._generation = 0  # bumped by flush() to abandon in-flight playout
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._last_decay_pcm: bytes | None = None

    # ------------------------------------------------------------- properties

    @property
    def is_playing(self) -> bool:
        """True between ``agent_speech_start`` and ``agent_speech_end``/flush."""
        return self._playing

    @property
    def depth_ms(self) -> float:
        """Buffered, not-yet-played audio in milliseconds."""
        return self._buffered_ms

    @property
    def played_ms(self) -> float:
        """Audio actually played (in playout time) for the current utterance."""
        return self._played_ms

    @property
    def last_decay_pcm(self) -> bytes | None:
        """The decayed PCM bytes generated during the most recent flush call."""
        return self._last_decay_pcm

    # ------------------------------------------------------------ public API

    def start(self) -> asyncio.Task[None]:
        """Spawn the playout task. Idempotent."""
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self.run())
        return self._task

    async def aclose(self) -> None:
        """Cancel and reap the playout task."""
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    def feed(self, chunk: bytes, *, turn_hint: Any = None) -> None:
        """Buffer a model audio chunk (arrival may be bursty).

        The first feed after idle/flush/complete opens a new utterance;
        ``turn_hint`` from that feed is attached to ``agent_speech_start``.
        """
        if not chunk:
            return
        if not self._utterance_open:
            self._utterance_open = True
            self._turn_hint = turn_hint
        elif self._turn_hint is None and turn_hint is not None:
            self._turn_hint = turn_hint
        for start in range(0, len(chunk), self._quantum_bytes):
            piece = chunk[start : start + self._quantum_bytes]
            self._buffer.append(piece)
            self._buffered_ms += pcm_duration_ms(piece, self._sample_rate)
        self._wake.set()

    def mark_turn_audio_complete(self) -> None:
        """Signal that the turn's audio has fully arrived
        (``generation_complete`` / ``turn_complete`` seen).

        Starts playout immediately if the jitter target was never reached
        (short utterance), and lets the buffer drain to ``agent_speech_end``.
        No-op if no utterance is open (e.g. an audio-less turn).
        """
        if not self._utterance_open:
            return
        self._complete = True
        self._wake.set()

    def flush(
        self, cause: str = "unspecified", decay_ms: float | None = None
    ) -> dict[str, float] | None:
        """Barge-in support: stop playout now and discard buffered audio.

        Applies a smooth raised-cosine decay envelope (150–250 ms) to the
        buffered audio to eliminate digital step-function click/pop transients,
        emits ``interrupted`` with ``played_ms`` (what the caller actually
        heard), ``unplayed_ms`` (discarded buffered audio; the
        generated-but-unsent remainder server-side is unknowable here), and
        ``cause`` (who cut playout — not why the model stopped) and returns
        ``played_ms``/``unplayed_ms``. Returns None if no utterance is open.
        After a flush the queue is immediately ready for the next utterance.

        Args:
            cause: token identifying the call site that triggered the flush.
                Vocabulary: ``server_yield`` (Live API signalled interruption),
                ``bench_deadline`` (trial wall-time or end-call deadline cut
                playout), ``bench_bargein_backstop`` (the double-talk window
                forced a cut), ``unspecified`` (default; used when the caller
                has not been updated yet).
            decay_ms: optional override for decay envelope duration in ms
                (defaults to self._decay_ms).
        """
        if not self._utterance_open:
            return None

        dur_decay = decay_ms if decay_ms is not None else self._decay_ms
        buffered_bytes = b"".join(self._buffer)
        self._last_decay_pcm = apply_raised_cosine_decay(
            buffered_bytes, self._sample_rate, dur_decay
        )

        result = {"played_ms": self._played_ms, "unplayed_ms": self._buffered_ms}
        self._generation += 1
        self._sink.emit("interrupted", self._clock.now_ms(), cause=cause, **result)
        self._reset_utterance()
        self._wake.set()
        return result

    # ----------------------------------------------------------- playout task

    async def run(self) -> None:
        """Playout loop: consume buffered PCM at exactly ``sample_rate``."""
        while True:
            await self._wait_for(self._ready_to_start)
            await self._play_utterance()

    def _ready_to_start(self) -> bool:
        return self._utterance_open and (
            self._buffered_ms >= self._jitter_target_ms or self._complete
        )

    async def _play_utterance(self) -> None:
        gen = self._generation
        started_at = self._clock.now_ms()
        # play_head is the playout-schedule position: the clock time at which
        # the last consumed sample finished "playing". It advances by exactly
        # each quantum's duration, and jumps forward only across starved gaps.
        play_head = started_at
        self._playing = True
        self._sink.emit("agent_speech_start", started_at, turn_hint=self._turn_hint)

        while True:
            if self._generation != gen:
                return  # flushed; flush() already reset state
            if self._buffer:
                piece = self._buffer[0]  # peek: in-flight audio counts unplayed
                dur = pcm_duration_ms(piece, self._sample_rate)
                deadline = play_head + dur
                if not await self._sleep_until(deadline, gen):
                    return  # flushed mid-quantum
                self._buffer.popleft()
                self._buffered_ms -= dur
                self._played_ms += dur
                if self._on_quantum is not None:
                    self._on_quantum(piece, play_head)
                play_head = deadline
            elif self._complete:
                break  # drained + complete: utterance over
            else:
                # UNDERRUN: buffer starved while more audio is expected.
                # Playout position pauses at play_head (bench-health gap, not
                # agent silence); measured and emitted once refill arrives.
                starve_start = play_head
                await self._wait_for(
                    lambda: self._generation != gen or bool(self._buffer) or self._complete
                )
                if self._generation != gen:
                    return
                if self._buffer:
                    now = self._clock.now_ms()
                    gap = now - starve_start
                    if gap > 0:
                        self._starved_ms += gap
                        self._sink.emit("underrun", now, starved_ms=gap)
                        play_head = now  # resume schedule after the gap

        # Timestamp at the schedule time the last sample finished playing —
        # exact even if the clock was advanced past it in one coarse step.
        self._sink.emit(
            "agent_speech_end",
            play_head,
            duration_ms=self._played_ms,
            starved_ms=self._starved_ms,
        )
        self._reset_utterance()
        if self._speech_end_gap_ms > 0:
            await self._sleep_until(play_head + self._speech_end_gap_ms, self._generation)

    def _reset_utterance(self) -> None:
        self._buffer.clear()
        self._buffered_ms = 0.0
        self._played_ms = 0.0
        self._starved_ms = 0.0
        self._utterance_open = False
        self._complete = False
        self._playing = False
        self._turn_hint = None

    # -------------------------------------------------------------- plumbing

    async def _wait_for(self, predicate: Callable[[], bool]) -> None:
        """Wait until predicate holds; woken by feed/mark/flush (task time,
        not clock time — arrivals are asynchronous events, not sleeps)."""
        while not predicate():
            self._wake.clear()
            if predicate():
                return
            await self._wake.wait()

    async def _sleep_until(self, deadline_ms: float, gen: int) -> bool:
        """Sleep on the injected clock until ``deadline_ms``, abandoning early
        on flush. Returns False if flushed, True once the deadline passed."""
        while True:
            if self._generation != gen:
                return False
            remaining = deadline_ms - self._clock.now_ms()
            if remaining <= 0:
                return True
            self._wake.clear()
            sleep_task = asyncio.get_running_loop().create_task(self._clock.sleep_ms(remaining))
            wake_task = asyncio.get_running_loop().create_task(self._wake.wait())
            try:
                await asyncio.wait({sleep_task, wake_task}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for t in (sleep_task, wake_task):
                    if not t.done():
                        t.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await t
