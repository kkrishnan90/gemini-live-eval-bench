"""Shared contracts for the audio bus (spec §7.3).

Every module in this package works against these types. The clock is
injectable so all timing behavior is deterministically testable: production
uses WallClock; tests use VirtualClock and advance time manually.

All PCM is 16-bit little-endian mono `bytes`. Uphill (user→model) audio is
16 kHz; downhill (model→"speaker") audio is 24 kHz.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Protocol, runtime_checkable

SAMPLE_RATE_USER = 16_000  # what the Live API accepts uphill
SAMPLE_RATE_AGENT = 24_000  # what the Live API emits downhill
BYTES_PER_SAMPLE = 2  # 16-bit PCM

CHUNK_MS_MIN = 20
CHUNK_MS_MAX = 40
CHUNK_MS_DEFAULT = 20

JITTER_TARGET_MS_DEFAULT = 150  # spec §7.3: 100–200 ms target depth


def pcm_duration_ms(payload: bytes, sample_rate: int) -> float:
    """Duration of a PCM payload in milliseconds."""
    return len(payload) / BYTES_PER_SAMPLE / sample_rate * 1000.0


@runtime_checkable
class Clock(Protocol):
    """Injectable time source. All bus timestamps come from ONE clock instance."""

    def now_ms(self) -> float: ...

    async def sleep_ms(self, duration_ms: float) -> None: ...


class WallClock:
    """Monotonic wall clock for real trials."""

    def __init__(self) -> None:
        self._t0 = time.monotonic()

    def now_ms(self) -> float:
        return (time.monotonic() - self._t0) * 1000.0

    async def sleep_ms(self, duration_ms: float) -> None:
        if duration_ms > 0:
            await asyncio.sleep(duration_ms / 1000.0)


class VirtualClock:
    """Manually advanced clock for deterministic tests.

    `sleep_ms` blocks until `advance()` has moved time past the deadline,
    so async code under test interleaves exactly as it would in real time.
    """

    def __init__(self) -> None:
        self._now_ms = 0.0
        self._wakeups: list[tuple[float, asyncio.Event]] = []

    def now_ms(self) -> float:
        return self._now_ms

    async def sleep_ms(self, duration_ms: float) -> None:
        if duration_ms <= 0:
            await asyncio.sleep(0)  # yield to the loop, as real sleep would
            return
        deadline = self._now_ms + duration_ms
        ev = asyncio.Event()
        self._wakeups.append((deadline, ev))
        await ev.wait()

    def advance(self, duration_ms: float) -> None:
        self._now_ms += duration_ms
        due = [(d, e) for d, e in self._wakeups if d <= self._now_ms]
        self._wakeups = [(d, e) for d, e in self._wakeups if d > self._now_ms]
        for _, ev in due:
            ev.set()


@runtime_checkable
class EventSink(Protocol):
    """Where bus modules report events. The recorder implements this by
    appending eval_schemas.BusEvent rows to bus_events.jsonl; tests use an
    in-memory list. `fields` must be JSON-serializable."""

    def emit(self, event_type: str, timestamp_ms: float, /, **fields: Any) -> None: ...


class ListSink:
    """In-memory EventSink for tests."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def emit(self, event_type: str, timestamp_ms: float, /, **fields: Any) -> None:
        self.events.append({"type": event_type, "timestamp_ms": timestamp_ms, **fields})


@runtime_checkable
class PerturbationStage(Protocol):
    """One stage of the uphill perturbation chain (spec §11). Stateful stages
    are allowed (e.g. noise beds track position); `reset()` is called at trial
    start. Chunks are 16 kHz 16-bit LE mono PCM."""

    def transform(self, chunk: bytes) -> bytes: ...

    def reset(self) -> None: ...
