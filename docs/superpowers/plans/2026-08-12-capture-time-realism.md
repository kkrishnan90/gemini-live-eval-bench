# Capture-Time Realism Overhaul Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make trial replay sound like one continuous, natural, real-world phone call by producing realism at capture time — a single continuous mic stream, as-played agent recording, one shared acoustic scene for voice+noise, and genuine double-talk barge-ins — with zero per-track postprocessing at assembly or playback.

**Architecture:** Replace the Pacer/SilenceKeeper pair with one fixed-grid `MicStream` (a virtual microphone that never stops); record the user channel append-only (gapless by construction) and the agent channel quantum-by-quantum as the playout clock plays it; move noise realism into stateful capture-chain stages (AGC → room reflections → noise bed → shared mic channel) so the model hears the same coupled scene the replay listener hears; make barge-in start the caller's speech *over* agent playout and cut only when the server yields (or a backstop). The web player prefers the single `conversation.wav` master.

**Tech Stack:** Python 3.12 (asyncio, numpy, scipy.signal), pytest with `VirtualClock`; React/TypeScript + WebAudio, vitest.

## Global Constraints

- All uphill PCM: 16 kHz 16-bit LE mono; downhill: 24 kHz 16-bit LE mono (audiobus/types.py).
- All timing through the injected `Clock`; never `time`/`asyncio.sleep` directly (deterministic under `VirtualClock`).
- The Live API requires a continuous uplink — silence frames must flow whenever the caller isn't speaking (VAD never fires otherwise).
- `user.wav` must contain exactly the post-chain PCM the model heard; `agent.wav` exactly what the virtual speaker played, when it played it.
- NO retroactive track manipulation: no fades, trims, crossfades, gain edits applied to already-captured audio; realism is produced in the live signal path only.
- Run Python tests as `.venv/bin/pytest <path> -v` from repo root; web tests as `cd web && npx vitest run <path>`.
- Behavior changes that are INTENDED (per user direction "eval must be as real-world as possible"): the model now hears the acoustic scene (AGC/room/mic-floor); barge-in trials now measure the server's real interruption reaction.

---

### Task 1: `MicStream` — one continuous fixed-grid uplink

**Files:**
- Create: `libs/audiobus/src/audiobus/mic.py`
- Modify: `libs/audiobus/src/audiobus/__init__.py` (export `MicStream`)
- Test: `libs/audiobus/tests/test_mic.py`

**Interfaces:**
- Consumes: `Clock`, `EventSink`, `PerturbationChain`, constants from `audiobus.types`.
- Produces: `class MicStream(clock, sink, send, chain=None, chunk_ms=CHUNK_MS_DEFAULT, prefill_ms=MIC_PREFILL_MS, min_rate=MIC_MIN_SYNTH_RATE)` with `start() -> asyncio.Task`, `async aclose()`, `async speak(pcm_16k: bytes, *, turn_index: int | None = None)`, `async speak_stream(blocks: AsyncIterator[bytes], *, turn_index: int | None = None)`. Emits `user_speech_start` / `user_speech_end` with the same field contract as the old `Pacer` (`duration_ms` on bytes path, `streamed: True` on stream path, `sent_ms`, `underrun_ms`, `cancelled`), timestamped at **grid time** so events are sample-aligned with the append-only WAV.

Key semantics (put in the module docstring): chunk *n* is sent no earlier than `origin + n*chunk_ms`; when the event loop falls behind, the loop sends without sleeping until caught up — content stays contiguous, so a scheduler stall can never punch a zero-hole mid-word. Silence keeps flowing during a stream's prefill gate (the noise bed never drops out). The final partial chunk of an utterance is zero-padded to a full grid chunk (only real audio counts toward `sent_ms`).

- [ ] **Step 1: Write the failing tests**

```python
# libs/audiobus/tests/test_mic.py
"""MicStream: one fixed grid for silence + utterances (no keeper/pacer split)."""
import asyncio

import numpy as np
import pytest

from audiobus.mic import MicStream
from audiobus.perturb import NoiseStage, PerturbationChain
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest libs/audiobus/tests/test_mic.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'audiobus.mic'`

- [ ] **Step 3: Implement `libs/audiobus/src/audiobus/mic.py`**

```python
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
stall can never punch a zero-hole mid-word. Bus events are stamped at grid
time, so they are sample-aligned with the append-only user WAV by
construction.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable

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

    @property
    def extra(self) -> dict[str, int]:
        return {} if self.turn_index is None else {"turn_index": self.turn_index}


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
        self._pending: deque[_Utterance] = deque()
        self._current: _Utterance | None = None
        self._stopped = False
        self._task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------- lifecycle

    def start(self) -> asyncio.Task[None]:
        self._task = asyncio.ensure_future(self._run())
        return self._task

    async def aclose(self) -> None:
        self._stopped = True
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    # ------------------------------------------------------------- speak API

    async def speak(self, pcm_16k: bytes, *, turn_index: int | None = None) -> None:
        """Queue one fully-synthesized utterance; resolves when spoken."""
        if not pcm_16k:
            return
        utt = _Utterance(turn_index=turn_index, done=True, streamed=False)
        utt.buf.extend(pcm_16k)
        utt.enqueued_at_ms = self._clock.now_ms()
        self._pending.append(utt)
        try:
            await utt.finished
        except asyncio.CancelledError:
            utt.cancelled = True
            raise
        if utt.error is not None:
            raise utt.error

    async def speak_stream(
        self, blocks: AsyncIterator[bytes], *, turn_index: int | None = None
    ) -> None:
        """Queue a still-synthesizing utterance; resolves when spoken.

        Silence keeps flowing on the grid while the prefill gate holds, so
        the acoustic scene (noise bed, comfort floor) never drops out.
        """
        utt = _Utterance(turn_index=turn_index, done=False, streamed=True)
        utt.enqueued_at_ms = self._clock.now_ms()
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
            out = self._chain.transform(chunk) if self._chain is not None else chunk
            if out:
                try:
                    await self._send(out)
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 — session mid-reconnect:
                    # best-effort send; the recording side is the caller's
                    # responsibility (record before send).
                    pass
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
            self._sink.emit(
                "user_speech_end",
                grid_ms,
                cancelled=utt.cancelled,
                sent_ms=utt.sent_ms,
                underrun_ms=utt.underrun_ms,
                **utt.extra,
            )
        if not utt.finished.done():
            utt.finished.set_result(None)
        if self._current is utt:
            self._current = None
```

- [ ] **Step 4: Export from `libs/audiobus/src/audiobus/__init__.py`** — add `MicStream` (and `MIC_PREFILL_MS`) to the existing import/`__all__` lists alongside `Pacer`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/pytest libs/audiobus/tests/test_mic.py -v`
Expected: 4 PASS. Note: if `pytest.mark.asyncio` isn't configured in this package, mirror whatever async-test pattern `libs/audiobus/tests/test_recorder.py` uses (it drives coroutines with `asyncio.run` + VirtualClock helpers) and adapt the tests to that harness style.

- [ ] **Step 6: Run the whole audiobus suite**

Run: `.venv/bin/pytest libs/audiobus/tests -v`
Expected: all PASS (nothing existing touched yet).

- [ ] **Step 7: Commit**

```bash
git add libs/audiobus/src/audiobus/mic.py libs/audiobus/src/audiobus/__init__.py libs/audiobus/tests/test_mic.py
git commit -m "feat(audiobus): MicStream — single fixed-grid continuous uplink"
```

---

### Task 2: Gapless recording — append-only user channel, as-played agent quanta

**Files:**
- Modify: `libs/audiobus/src/audiobus/recorder.py:155-164` (`record_user`)
- Modify: `libs/audiobus/src/audiobus/playout.py` (`PlayoutQueue.__init__`, `_play_utterance`)
- Test: `libs/audiobus/tests/test_recorder.py`, `libs/audiobus/tests/test_playout.py` (or the existing playout test file — locate with `grep -rl PlayoutQueue libs/audiobus/tests`)

**Interfaces:**
- Produces: `TrialRecorder.record_user(pcm)` — append-only after a one-time leading-silence fill (first call only). `PlayoutQueue(clock, sink, ..., on_quantum: Callable[[bytes, float], None] | None = None)` — `on_quantum(piece, quantum_start_play_head_ms)` fires for every quantum the moment it finishes playing. `record_agent(pcm, start_ms)` is unchanged and will be driven per-quantum in Task 3.

- [ ] **Step 1: Write the failing tests**

Add to `libs/audiobus/tests/test_recorder.py` (follow the file's existing VirtualClock fixture style):

```python
def test_record_user_is_append_only_after_lead(tmp_path):
    clock = VirtualClock()
    rec = TrialRecorder(tmp_path, clock)
    clock.advance(1000.0)  # mic starts 1 s after recorder construction
    rec.record_user(b"\x01\x00" * 320)  # 20 ms
    clock.advance(37.0)  # wall clock jitters ahead — must NOT insert zeros
    rec.record_user(b"\x02\x00" * 320)
    rec.close()
    with wave.open(str(tmp_path / "user.wav"), "rb") as w:
        frames = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    lead = 16000  # 1000 ms of leading silence, once
    assert np.all(frames[:lead] == 0)
    voiced = frames[lead : lead + 640]
    assert np.all(voiced[:320] == 1)
    assert np.all(voiced[320:] == 2)  # back-to-back: no mid-stream splice
```

Add a playout test (same harness the existing PlayoutQueue tests use):

```python
def test_on_quantum_reports_played_pieces_at_play_head():
    # feed one 60 ms utterance, let it play out fully on VirtualClock,
    # assert on_quantum was called 3x with 20 ms pieces and start times
    # spaced exactly 20 ms apart starting at agent_speech_start.
    seen = []
    queue = PlayoutQueue(clock, sink, on_quantum=lambda p, t: seen.append((len(p), t)))
    ...
    assert [n for n, _ in seen] == [960, 960, 960]  # 20 ms @ 24 kHz * 2 B
    t0 = seen[0][1]
    assert [t - t0 for _, t in seen] == pytest.approx([0.0, 20.0, 40.0])
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest libs/audiobus/tests/test_recorder.py -v -k append_only` then the playout test.
Expected: FAIL (`record_user` inserts 37 ms of zeros; `on_quantum` unexpected keyword).

- [ ] **Step 3: Implement `record_user` append-only**

Replace `recorder.py` `record_user` body:

```python
    def record_user(self, pcm: bytes) -> None:
        """Append one post-chain uplink chunk.

        The MicStream grid guarantees wall-clock cadence and contiguity, so
        the user channel is a gapless 1:1 stream by construction. The only
        silence ever inserted is the one-time lead from recorder start to
        the first mic chunk (the session-connect window).
        """
        if self.user._frames_written == 0:
            lead_ms = max(0.0, self.clock.now_ms() - self.start_time_ms)
            self.user.write_silence(lead_ms)
        self.user.write(pcm)
```

(Expose `_frames_written` via a small `ChannelRecorder.empty` property if the underscore access offends lint: `@property def empty(self) -> bool: return self._frames_written == 0`.)

- [ ] **Step 4: Implement `on_quantum` in `PlayoutQueue`**

In `playout.py.__init__`, add parameter `on_quantum: Callable[[bytes, float], None] | None = None` and store `self._on_quantum = on_quantum`. In `_play_utterance`, in the `if self._buffer:` branch after the successful `_sleep_until` (recorder.py analog — playout.py lines 214-222), change to:

```python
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
```

- [ ] **Step 5: Update existing recorder tests** — any test asserting `record_user` inserts per-chunk gap silence must be updated to the new contract (append-only + one-time lead). Keep `record_agent` gap-fill tests unchanged.

- [ ] **Step 6: Run the audiobus suite**

Run: `.venv/bin/pytest libs/audiobus/tests -v`
Expected: all PASS.

- [ ] **Step 7: Commit**

```bash
git add libs/audiobus
git commit -m "feat(audiobus): append-only user channel + as-played agent quantum tap"
```

---

### Task 3: Worker wiring — MicStream replaces Pacer+SilenceKeeper; agent recorded as played

**Files:**
- Modify: `services/trial-worker/src/trial_worker/worker.py`
- Test: `services/trial-worker/tests/test_worker.py`, `services/trial-worker/tests/test_worker_perturb.py`

**Interfaces:**
- Consumes: `MicStream` (Task 1), `PlayoutQueue(on_quantum=...)` (Task 2).
- Produces: worker with no `SilenceKeeper`, no `Pacer`; `_converse_inner(..., mic: MicStream, ...)`. `AgentPlayoutTap` no longer writes WAV audio — it keeps `feed` pass-through, `total_fed_bytes`, `current_utterance_ms`, `is_playing`, `wait_agent_speech_end`, and pins the flush marker on `interrupted`.

- [ ] **Step 1: Update `AgentPlayoutTap`** — delete `_on_speech_start` and `_on_speech_end` entirely; replace `_on_interrupted` with marker-only:

```python
    def _on_interrupted(self, _fields: dict[str, Any]) -> None:
        # Audio is already on disk as played (PlayoutQueue.on_quantum);
        # only the flush position needs pinning.
        self._recorder.record_agent_flush()
        self._fed.clear()
```

Also in `__init__`: keep only `tee.on("interrupted", self._on_interrupted)` plus a new `tee.on("agent_speech_end", lambda _f: self._fed.clear())` so `current_utterance_ms` resets per utterance. Delete `self._utterance_start_ms`.

- [ ] **Step 2: Delete `SilenceKeeper`** (class + all references) and the `StreamedUtterance` consumer plumbing that assumed pacer semantics stays (StreamedUtterance itself is still used — `MicStream.speak_stream` consumes it as an async iterator).

- [ ] **Step 3: Rewire `run()`**

```python
        queue = PlayoutQueue(
            clock,
            tee,
            on_quantum=lambda piece, start_ms: recorder.record_agent(piece, start_ms=start_ms),
        )
        tap = AgentPlayoutTap(queue, tee, recorder)
        ...
        async def send_uphill(chunk: bytes) -> None:
            # Record FIRST (the mic keeps running even mid-reconnect), then
            # send; user.wav is exactly the post-chain stream, gapless.
            if not chunk:
                return
            recorder.record_user(chunk)
            await leg.send_audio(chunk)

        mic = MicStream(clock, tee, send_uphill, chain=chain)
```

Replace `keeper.start()` with `mic.start()`, `await keeper.aclose()` with `await mic.aclose()`, and pass `mic=mic` (dropping `keeper=`/`pacer=`) through `_converse` / `_converse_inner`.

- [ ] **Step 4: Replace the speaking block in `_converse_inner`**

```python
                if brain_turn.text:
                    turn_index += 1
                    tee.emit(
                        "user_speech",
                        clock.now_ms(),
                        speaker="user",
                        turn=turn_index,
                        text=brain_turn.text,
                    )
                    try:
                        if isinstance(pcm, StreamedUtterance):
                            await mic.speak_stream(pcm, turn_index=turn_index)
                        else:
                            await mic.speak(pcm, turn_index=turn_index)
                    finally:
                        await self._drain_stream_cleanup(pcm)
```

(The barge-in overlap variant of this block lands in Task 4.)

- [ ] **Step 5: Update tests** — in `test_worker.py` / `test_worker_perturb.py`: replace `SilenceKeeper` references. `test_keeper_silence_carries_the_noise_bed` becomes `test_mic_silence_carries_the_noise_bed`: run a short trial with a noise spec and assert every 20 ms window of `user.wav` between utterances has bed-level RMS (no zero windows, no ~33 Hz amplitude dicing):

```python
    frames = np.frombuffer(user_wav_frames, dtype=np.int16).astype(np.float64)
    win = 320  # 20 ms @ 16 kHz
    start = int(0.5 * 16000)  # skip the pre-mic lead fill
    rms = [np.sqrt(np.mean(frames[i : i + win] ** 2)) for i in range(start, len(frames) - win, win)]
    assert min(rms) > 0.25 * np.median(rms)
```

- [ ] **Step 6: Run the worker suite**

Run: `.venv/bin/pytest services/trial-worker/tests -v`
Expected: all PASS (barge-in ordering tests still pass — flush behavior unchanged until Task 4).

- [ ] **Step 7: Commit**

```bash
git add services/trial-worker libs/audiobus
git commit -m "feat(worker): single-mic uplink + as-played agent recording (no keeper/pacer)"
```

---

### Task 4: Real double-talk barge-in

**Files:**
- Modify: `services/trial-worker/src/trial_worker/worker.py` (`_converse_inner`, new constant)
- Test: `services/trial-worker/tests/test_worker_perturb.py`

**Interfaces:**
- Produces: constant `BARGE_IN_MAX_OVERLAP_MS = 2000.0`. New flow: on `TurnTrigger.BARGE_IN` the worker does NOT flush; it starts the caller's utterance over agent playout, then flushes only if the server hasn't reacted (`interrupted` via `session.py` → `queue.flush()`) within the backstop. Recorded timelines now genuinely overlap.

- [ ] **Step 1: Write the failing test** (replace the current no-overlap assertions around `test_worker_perturb.py:130-149`)

```python
def test_bargein_produces_real_overlap_and_backstop_cut(...):
    # bargein-p1 condition against the fake leg (which never sends a
    # server-side interrupted): expect
    #   1) user_speech_start occurs while the agent utterance is still
    #      playing (user_speech_start.ts < interrupted.ts), and
    #   2) the local backstop cuts playout BARGE_IN_MAX_OVERLAP_MS after
    #      the caller started (interrupted.ts - user_speech_start.ts
    #      == pytest.approx(BARGE_IN_MAX_OVERLAP_MS, abs=40)).
    events = run_trial_with_bargein()  # reuse the file's existing harness
    us = next(e for e in events if e["type"] == "user_speech_start")
    cut = next(e for e in events if e["type"] == "interrupted")
    assert us["timestamp_ms"] < cut["timestamp_ms"]
    assert cut["timestamp_ms"] - us["timestamp_ms"] == pytest.approx(2000.0, abs=40.0)
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest services/trial-worker/tests/test_worker_perturb.py -v -k overlap`
Expected: FAIL — today `interrupted` precedes `user_speech_start`.

- [ ] **Step 3: Implement**

Add near the other constants in `worker.py`:

```python
#: §11.4 realistic barge-in: maximum double-talk window before the bench
#: cuts agent playout itself (models a caller who keeps talking until the
#: agent yields; the server normally reacts well before this).
BARGE_IN_MAX_OVERLAP_MS = 2000.0
```

In `_converse_inner`, change the BARGE_IN branch to only remember the trigger (no flush):

```python
                trigger = await policy.wait_for_turn(
                    tap, utterance_duration_ms=tap.current_utterance_ms or None
                )
                overlap = trigger is TurnTrigger.BARGE_IN
```

and replace the Task-3 speaking block with:

```python
                if brain_turn.text:
                    turn_index += 1
                    tee.emit("user_speech", clock.now_ms(), speaker="user",
                             turn=turn_index, text=brain_turn.text)
                    speak = (mic.speak_stream(pcm, turn_index=turn_index)
                             if isinstance(pcm, StreamedUtterance)
                             else mic.speak(pcm, turn_index=turn_index))
                    speak_task = asyncio.ensure_future(speak)
                    try:
                        if overlap and tap.is_playing:
                            # §11.4 double-talk: the caller talks OVER the
                            # agent. Playout continues until the server
                            # yields (server interrupted → session flush)
                            # or the backstop expires.
                            waiter = asyncio.ensure_future(tee.wait_agent_speech_end())
                            try:
                                await _race_clock(clock, waiter, BARGE_IN_MAX_OVERLAP_MS)
                            finally:
                                if not waiter.done():
                                    waiter.cancel()
                                    with contextlib.suppress(asyncio.CancelledError):
                                        await waiter
                            if tap.is_playing:
                                tap.flush()  # model refused to yield: cut now
                        await speak_task
                    finally:
                        if not speak_task.done():
                            speak_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await speak_task
                        await self._drain_stream_cleanup(pcm)
```

`overlap` resets naturally each iteration. NOTE: `overlap` is read at the *next* loop iteration's speaking block (trigger fires before the reply is awaited) — keep the variable in scope across the `reply_task` await that sits between them, exactly where the old `tap.flush()` call was removed.

- [ ] **Step 4: Reconcile the deadline race** — the backstop wait consumes up to 2 s of trial budget; the existing `if clock.now_ms() >= deadline_ms` check after the trigger stays as-is (the overlap window is bounded, and `asyncio.timeout` backstops wall time).

- [ ] **Step 5: Run suites**

Run: `.venv/bin/pytest services/trial-worker/tests -v`
Expected: all PASS, including updated determinism tests (`bargein` fraction draws unchanged — only the cut mechanics moved).

- [ ] **Step 6: Commit**

```bash
git add services/trial-worker
git commit -m "feat(worker): real double-talk barge-in — cut on server yield or backstop"
```

---

### Task 5: Acoustic scene — AGC, room reflections, shared mic channel, Lombard effect

**Files:**
- Modify: `libs/audiobus/src/audiobus/perturb.py` (new stages + `chain_and_directives`)
- Modify: `services/trial-worker/src/trial_worker/worker.py` (Lombard style hint)
- Test: `libs/audiobus/tests/test_perturb.py` (or wherever NoiseStage tests live — `grep -rl NoiseStage libs/audiobus/tests`), `services/trial-worker/tests/test_worker_perturb.py`

**Interfaces:**
- Produces: `AgcStage()`, `RoomStage(sample_rate=SAMPLE_RATE_USER)`, `MicChannelStage(seed=0, sample_rate=SAMPLE_RATE_USER)` (all satisfying `PerturbationStage`); `chain_and_directives(spec, *, bed_dir=None, speech_ref_rms=None, scene=True)` building `[Agc, Room, (Noise), MicChannel, (degradation...)]`; worker constant `LOMBARD_SNR_DB = 12.0`.

- [ ] **Step 1: Write failing tests**

```python
def test_scene_chain_built_even_without_spec():
    chain, _ = chain_and_directives(None)
    names = [type(s).__name__ for s in chain.stages]
    assert names == ["AgcStage", "RoomStage", "MicChannelStage"]
    chain_off, _ = chain_and_directives(None, scene=False)
    assert chain_off.stages == []


def test_agc_converges_hot_voice_to_target():
    stage = AgcStage()
    hot = (np.full(320, int(32768 * 10 ** (-8 / 20)), dtype=np.int16)).tobytes()  # −8 dBFS
    out = hot
    for _ in range(80):  # 1.6 s of chunks: plenty for ±0.5 dB/chunk
        out = stage.transform(hot)
    rms = np.sqrt(np.mean(np.frombuffer(out, np.int16).astype(np.float64) ** 2))
    target = 32768 * 10 ** (-20 / 20)
    assert rms == pytest.approx(target, rel=0.15)


def test_agc_freezes_gain_through_silence():
    stage = AgcStage()
    for _ in range(40):
        stage.transform((np.full(320, 4000, dtype=np.int16)).tobytes())
    g = stage._gain_db
    for _ in range(40):
        stage.transform(b"\x00" * 640)
    assert stage._gain_db == g


def test_mic_channel_kills_digital_black():
    stage = MicChannelStage(seed=3)
    out = np.frombuffer(stage.transform(b"\x00" * 640), np.int16).astype(np.float64)
    assert 0.0 < np.sqrt(np.mean(out**2)) < 60.0  # faint floor, ~−60 dBFS


def test_room_stage_is_chunk_boundary_transparent():
    rng = np.random.default_rng(11)
    sig = rng.integers(-8000, 8000, 960, dtype=np.int16)
    whole = RoomStage()
    ref = np.frombuffer(whole.transform(sig.tobytes()), np.int16)
    chunked = RoomStage()
    parts = [chunked.transform(sig[i : i + 320].tobytes()) for i in range(0, 960, 320)]
    got = np.frombuffer(b"".join(parts), np.int16)
    assert np.array_equal(ref, got)  # state carry ⇒ identical to one-shot
```

- [ ] **Step 2: Run to verify failure** — `.venv/bin/pytest libs/audiobus/tests -v -k "scene or agc or mic_channel or room"` → FAIL (names not defined).

- [ ] **Step 3: Implement the stages in `perturb.py`** (insert after `GainStage`)

```python
# ---------------------------------------------------------- capture scene


class AgcStage:
    """Speech-referenced mic gain (the caller's phone AGC).

    Nudges utterance level toward −20 dBFS: at most ±0.5 dB per chunk,
    bounded to ±12 dB total, adapting ONLY on chunks whose input RMS clears
    a speech gate — the gain is frozen through silence so the scene's noise
    floor never pumps. Placed FIRST in the chain, this makes the NoiseStage
    fixed −20 dBFS SNR reference true by construction for every TTS voice.
    """

    TARGET_RMS = 32768.0 * 10.0 ** (-20.0 / 20.0)
    GATE_RMS = 32768.0 * 10.0 ** (-45.0 / 20.0)
    MAX_GAIN_DB = 12.0
    STEP_DB = 0.5

    def __init__(self) -> None:
        self._gain_db = 0.0

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        rms = float(np.sqrt(np.mean(x**2)))
        if rms > self.GATE_RMS:
            applied = rms * 10.0 ** (self._gain_db / 20.0)
            err_db = 20.0 * np.log10(self.TARGET_RMS / max(applied, 1e-9))
            step = float(np.clip(err_db, -self.STEP_DB, self.STEP_DB))
            self._gain_db = float(np.clip(self._gain_db + step, -self.MAX_GAIN_DB, self.MAX_GAIN_DB))
        out = np.clip(np.rint(x * 10.0 ** (self._gain_db / 20.0)), _INT16_MIN, _INT16_MAX)
        return out.astype(np.int16).tobytes()

    def reset(self) -> None:
        self._gain_db = 0.0


class RoomStage:
    """Sparse early reflections: the caller's voice exists in a small space.

    Three FIR taps (13/23/37 ms at −13/−18/−23 dB) with history carried
    across chunks — bit-identical to one-shot filtering, so chunking adds
    no seams. The noise bed is NOT run through this stage (it sits before
    NoiseStage in the chain): beds are real room recordings already.
    """

    TAPS_MS = (13.0, 23.0, 37.0)
    GAINS = (0.22, 0.13, 0.07)

    def __init__(self, sample_rate: int = 16_000) -> None:
        self._delays = [int(sample_rate * t / 1000.0) for t in self.TAPS_MS]
        self._max_delay = max(self._delays)
        self._hist = np.zeros(self._max_delay, dtype=np.float64)

    def transform(self, chunk: bytes) -> bytes:
        if not chunk:
            return chunk
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        buf = np.concatenate([self._hist, x])
        y = x.copy()
        for d, g in zip(self._delays, self.GAINS, strict=True):
            y += g * buf[len(buf) - len(x) - d : len(buf) - d]
        self._hist = buf[-self._max_delay :]
        out = np.clip(np.rint(y), _INT16_MIN, _INT16_MAX)
        return out.astype(np.int16).tobytes()

    def reset(self) -> None:
        self._hist = np.zeros(self._max_delay, dtype=np.float64)


class MicChannelStage:
    """One shared capture channel for voice + environment.

    2nd-order Butterworth high-pass (90 Hz) and low-pass (7 kHz) with filter
    state carried across chunks (no per-chunk edge artifacts), plus a faint
    seeded comfort floor (−60 dBFS gaussian) so 'silence' is room-quiet, not
    digital black. Placed AFTER NoiseStage: voice and bed leave the chain
    wearing the same microphone fingerprint — the glue that makes the bed
    read as the caller's environment instead of an overlaid track.
    """

    COMFORT_DBFS = -60.0

    def __init__(self, seed: int = 0, sample_rate: int = 16_000) -> None:
        from scipy.signal import butter

        self._b_hp, self._a_hp = butter(2, 90.0 / (sample_rate / 2.0), "highpass")
        self._b_lp, self._a_lp = butter(2, 7000.0 / (sample_rate / 2.0), "lowpass")
        self._seed = seed
        self._comfort = 32768.0 * 10.0 ** (self.COMFORT_DBFS / 20.0)
        self.reset()

    def transform(self, chunk: bytes) -> bytes:
        from scipy.signal import lfilter

        if not chunk:
            return chunk
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
        x = x + self._rng.standard_normal(x.size) * self._comfort
        y, self._zi_hp = lfilter(self._b_hp, self._a_hp, x, zi=self._zi_hp)
        y, self._zi_lp = lfilter(self._b_lp, self._a_lp, y, zi=self._zi_lp)
        out = np.clip(np.rint(y), _INT16_MIN, _INT16_MAX)
        return out.astype(np.int16).tobytes()

    def reset(self) -> None:
        self._zi_hp = np.zeros(max(len(self._a_hp), len(self._b_hp)) - 1)
        self._zi_lp = np.zeros(max(len(self._a_lp), len(self._b_lp)) - 1)
        self._rng = np.random.default_rng(self._seed)
```

- [ ] **Step 4: Update `chain_and_directives`** — add `scene: bool = True` keyword; build stages as:

```python
    stages: list[PerturbationStage] = []
    seed = spec.seed if spec is not None and spec.seed is not None else 0
    if scene:
        stages.append(AgcStage())
        stages.append(RoomStage())
    if spec is not None and spec.noise is not None:
        bed_pcm = load_bed(resolve_bed_path(spec.noise.bed, bed_dir))
        stages.append(NoiseStage(bed_pcm, spec.noise.snr_db, speech_ref_rms=speech_ref_rms))
    if scene:
        stages.append(MicChannelStage(seed=seed))
    if spec is not None and spec.degradation is not None:
        ...existing degradation block unchanged...
```

Remove the early `if spec is None: return PerturbationChain(), Directives()` and guard the directives construction at the end:

```python
    directives = (
        Directives()
        if spec is None
        else Directives(
            accent_profile=spec.accent,
            persona_override=spec.behavior,
            barge_in=spec.barge_in,
        )
    )
    return PerturbationChain(stages), directives
```

Update any existing test that asserts the None-spec chain is empty to pass `scene=False`.

- [ ] **Step 5: Lombard effect in the worker** — add constant and profile adjustment in `run()` right after the profile is resolved (`worker.py:441-449`):

```python
#: noise SNR at or below which the simulated caller raises their voice
#: (Lombard effect) via the TTS style prompt.
LOMBARD_SNR_DB = 12.0
```

```python
        noise = spec.perturbation.noise if spec.perturbation is not None else None
        if noise is not None and noise.snr_db <= LOMBARD_SNR_DB:
            # Lombard effect: people in loud places speak louder and more
            # deliberately — the missing vocal-effort half of the §11.2 scene.
            effort = (
                "You are on the phone from a very loud place; speak noticeably "
                "louder, slower and more deliberately, raising your voice to be "
                "heard over heavy background noise"
                if noise.snr_db <= 5.0
                else "You are calling from a noisy place; speak a bit louder and "
                "more clearly than usual over the steady background noise"
            )
            style = f"{profile.style_prompt}. {effort}" if profile.style_prompt else effort
            profile = dataclasses.replace(profile, style_prompt=style)
```

(If `VoiceProfile` is not a dataclass, construct a copy with the same fields explicitly — check `services/trial-worker/src/trial_worker/tts/base.py`.) Add a worker test asserting the adapter received a style prompt containing "louder" when `snr_db=5` and an unchanged prompt when no noise spec is set (the existing fake adapter records `profile` per call).

- [ ] **Step 6: Run both suites**

Run: `.venv/bin/pytest libs/audiobus/tests services/trial-worker/tests -v`
Expected: all PASS. Watch for: NoiseStage SNR tests must still pass (Agc/Room precede it but its gain math is untouched); e2e smoke RMS assertions may need small tolerance updates for the −60 dBFS floor and 90 Hz/7 kHz shaping.

- [ ] **Step 7: Commit**

```bash
git add libs/audiobus services/trial-worker
git commit -m "feat(scene): AGC + room reflections + shared mic channel + Lombard effect"
```

---

### Task 6: `conversation.wav` as a true listening master + manifest v2

**Files:**
- Modify: `libs/audiobus/src/audiobus/recorder.py` (`_generate_stereo_master`, `close`)
- Test: `libs/audiobus/tests/test_recorder.py`

**Interfaces:**
- Produces: `conversation.wav` = gently-panned two-voice mixdown (user 0.68L/0.34R, agent 0.34L/0.68R — both voices present in both ears, mild spatial separation like a call recorder), duration reported from actual master frames; `manifest["format_version"] = 2` at top level.

- [ ] **Step 1: Write failing tests**

```python
def test_master_is_center_weighted_not_hard_panned(tmp_path):
    ...build recorder, record 100 ms of constant user PCM and agent PCM, close...
    with wave.open(str(tmp_path / "conversation.wav"), "rb") as w:
        frames = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2)
    # both voices audible on both channels during their spans
    assert np.abs(frames[:, 0]).max() > 0 and np.abs(frames[:, 1]).max() > 0
    # a user-only span leaks into BOTH channels (no 100% pan)
    ...locate user-only span, assert right channel RMS > 0.3 * left channel RMS...


def test_manifest_has_format_version_2(tmp_path):
    ...close recorder, read manifest.json...
    assert manifest["format_version"] == 2
```

- [ ] **Step 2: Run to verify failure** — hard-panned master leaves the opposite channel at exactly 0.

- [ ] **Step 3: Implement** — in `_generate_stereo_master`, replace the `column_stack` line with:

```python
        u = u_resampled.astype(np.float64)
        a = a_samples.astype(np.float64)
        # Listening master: both voices in both ears with mild separation —
        # what a call recorder in the room would capture, not two split
        # tracks. Samples are untouched apart from this fixed mix matrix.
        left = np.clip(np.rint(0.68 * u + 0.34 * a), -32768, 32767)
        right = np.clip(np.rint(0.34 * u + 0.68 * a), -32768, 32767)
        stereo_samples = (
            np.column_stack((left, right)).astype(np.int16).tobytes()
        )
        self._master_frames = len(left)
```

and in the manifest block: `"duration_ms": getattr(self, "_master_frames", 0) * 1000.0 / SAMPLE_RATE_AGENT` for the conversation entry, plus `"format_version": 2,` as the first key of the manifest dict.

- [ ] **Step 4: Run** — `.venv/bin/pytest libs/audiobus/tests/test_recorder.py -v` → all PASS (update any test asserting hard-pan or the old conversation duration source).

- [ ] **Step 5: Commit**

```bash
git add libs/audiobus
git commit -m "feat(recorder): center-weighted conversation master + manifest format_version 2"
```

---

### Task 7: Web player — play the master, fix the sentinel, flag legacy bundles

**Files:**
- Modify: `web/src/drilldown/Transport.ts`, `web/src/screens/TrialDrilldown.tsx`, `web/src/lib/timeline.ts` (TrialManifest type)
- Test: `web/src/screens/TrialDrilldown.test.tsx`

**Interfaces:**
- Produces: `Transport(userBuffer, agentBuffer, durationMs, { onEnded?, mixBuffer? })` — when `mixBuffer` is set, playback is that single decoded `conversation.wav` buffer (ONE source node; user/agent buffers remain for waveform painting only); otherwise the existing dual-source fallback. Sentinel `onended` now also stops sources. `TrialManifest` gains `format_version?: number`; drill-down shows a "Legacy recording" note when it isn't `2`.

- [ ] **Step 1: Write failing tests** in `TrialDrilldown.test.tsx` (follow the file's existing Transport unit-test style): (a) constructing `Transport(u, a, 1000, { mixBuffer: m })` and calling `play(0)` creates exactly one buffer source (mock `AudioContext` per the file's existing pattern); (b) sentinel `onended` stops started sources; (c) rendering the screen with a manifest lacking `format_version` shows text matching `/legacy recording/i`.

- [ ] **Step 2: Run to verify failure** — `cd web && npx vitest run src/screens/TrialDrilldown.test.tsx`.

- [ ] **Step 3: Implement `Transport` changes**

```ts
  constructor(
    userBuffer: AudioBuffer | null,
    agentBuffer: AudioBuffer | null,
    durationMsOrUserSlices: number | unknown[],
    optionsOrAgentSlices?:
      | { skipSilences?: boolean; onEnded?: () => void; mixBuffer?: AudioBuffer | null }
      | unknown[],
    ...
  ) {
    ...existing overload handling...
    this.mixBuffer = opts?.mixBuffer ?? null
  }

  play(fromBusMs: number): void {
    ...
    // Prefer the server-side conversation master: ONE continuous source,
    // zero client-side track summing.
    const lanes = this.mixBuffer ? [this.mixBuffer] : [this.userBuffer, this.agentBuffer]
    for (const buffer of lanes) {
      if (buffer && offsetS < buffer.duration) {
        const src = ctx.createBufferSource()
        src.buffer = buffer
        src.connect(ctx.destination)
        src.start(t0, offsetS)
        this.sources.push(src)
      }
    }
    ...
    sentinel.onended = () => {
      if (this._playing) {
        this._playing = false
        this.startedAtBusMs = this.durationMs
        this.stopSources()          // buffers must not outlive the timeline
        this.onEnded?.()
      }
    }
```

- [ ] **Step 4: Wire in `TrialDrilldown.tsx`** — extend the decode effect (lines 234-248) to also decode `bundle.conversationWav`, store `{ user, agent, mix }`, pass `mixBuffer: buffers.mix` in the Transport options (line 261-266), and add the legacy note near the player controls:

```tsx
{data.data?.manifest && data.data.manifest.format_version !== 2 && (
  <span className="legacy-note">Legacy recording — replay timing may be approximate</span>
)}
```

Add `format_version?: number` to the `TrialManifest` interface in `web/src/lib/timeline.ts`.

- [ ] **Step 5: Run web tests + typecheck**

Run: `cd web && npx vitest run && npx tsc --noEmit`
Expected: all PASS.

- [ ] **Step 6: Commit**

```bash
git add web
git commit -m "feat(web): play the conversation master, sentinel stop fix, legacy badge"
```

---

### Task 8: Full-suite verification + prefill constant cleanup

**Files:**
- Modify: `libs/audiobus/src/audiobus/uplink.py:39` (comment only — `STREAM_PREFILL_MS` is now legacy; MicStream owns prefill at 750 ms)
- Test: everything

- [ ] **Step 1:** `.venv/bin/pytest libs services -v` — all Python suites green.
- [ ] **Step 2:** `cd web && npx vitest run && npx tsc --noEmit` — green.
- [ ] **Step 3:** Grep for leftovers: `grep -rn "SilenceKeeper\|pacer\." services/trial-worker/src` → no live references (Pacer class stays in audiobus for backcompat, unused by the worker).
- [ ] **Step 4:** Commit any stragglers; final commit `chore: capture-time realism v0.8 — full suite green`.

## Verification of the user-facing symptoms (manual, post-implementation)

1. Run one noisy trial (`traffic-india`, snr 8) and inspect `user.wav`: no zero-runs between speech chunks (`python - <<'EOF'` numpy scan for ≥5 ms exact-zero runs inside utterance spans), bed RMS stable through turn gaps.
2. Run one `bargein-p1` trial: bus events show `user_speech_start` < `interrupted`; audible double-talk in `conversation.wav`.
3. Replay both in the SPA: single master playback, no seams at turn boundaries, noise reads as the caller's environment (shared mic fingerprint + Lombard voice).
