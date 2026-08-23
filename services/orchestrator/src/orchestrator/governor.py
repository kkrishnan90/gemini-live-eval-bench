"""Concurrency governor (§5.1): named capacity pools, awaited not autoscaled.

"The governor, not autoscaling, is the true throttle" — Vertex allows up to
1,000 concurrent Live sessions, but Live sessions, Gemini text QPM and TTS
QPS are shared with judges and generation. Each pool is an async token
bucket (semaphore semantics); callers hold a slot for the duration of the
governed operation:

    async with governor.slot("live_sessions", weight=2):
        result = await run_trial(spec)

``headroom()`` exposes free/capacity per pool for the run-health monitor
(alert at 70% utilisation per §12).
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

__all__ = ["DEFAULT_POOLS", "Governor", "governor_from_env"]

#: local-dev defaults; production comes from env / run config.
DEFAULT_POOLS: dict[str, int] = {
    "trials": 3,
    "live_sessions": 3,
    "gemini_qpm": 60,
    "tts_qps": 10,
}


class _WeightedPool:
    """Atomic weighted async limiter.

    Acquiring N ordinary semaphores one at a time can deadlock when two
    dual-Live trials each hold one of two available tokens.  A condition
    makes the capacity check and reservation one atomic operation.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.in_use = 0
        self._condition = asyncio.Condition()

    async def acquire(self, weight: int) -> None:
        if weight < 1:
            raise ValueError(f"weight must be >= 1, got {weight}")
        if weight > self.capacity:
            raise ValueError(f"weight {weight} exceeds pool capacity {self.capacity}")
        async with self._condition:
            await self._condition.wait_for(lambda: self.in_use + weight <= self.capacity)
            self.in_use += weight

    async def release(self, weight: int) -> None:
        async with self._condition:
            self.in_use -= weight
            if self.in_use < 0:  # defensive: only Governor owns releases
                raise RuntimeError("weighted pool released below zero")
            self._condition.notify_all()


class Governor:
    """Named async token-bucket pools with headroom gauges."""

    def __init__(self, caps: dict[str, int] | None = None) -> None:
        caps = dict(caps if caps is not None else DEFAULT_POOLS)
        for name, cap in caps.items():
            if cap < 1:
                raise ValueError(f"pool {name!r}: cap must be >= 1, got {cap}")
        self._caps = caps
        self._pools = {name: _WeightedPool(cap) for name, cap in caps.items()}

    @property
    def pools(self) -> dict[str, int]:
        return dict(self._caps)

    @asynccontextmanager
    async def slot(self, pool: str, *, weight: int = 1) -> AsyncIterator[None]:
        """Atomically acquire ``weight`` slots for the duration of the block."""
        limiter = self._pools[pool]  # KeyError on unknown pool: config bug
        await limiter.acquire(weight)
        try:
            yield
        finally:
            await limiter.release(weight)

    def headroom(self) -> dict[str, dict[str, int | float]]:
        """Monitoring gauges: capacity / in-use / free / utilisation per pool."""
        return {
            name: {
                "capacity": cap,
                "in_use": self._pools[name].in_use,
                "free": cap - self._pools[name].in_use,
                "utilization": self._pools[name].in_use / cap,
            }
            for name, cap in self._caps.items()
        }


def governor_from_env(env: dict[str, str] | None = None) -> Governor:
    """Build a governor from GOVERNOR_* env vars (local default cap 3)."""
    env = env if env is not None else dict(os.environ)
    return Governor(
        {
            "trials": int(env.get("GOVERNOR_TRIAL_CAP", DEFAULT_POOLS["trials"])),
            "live_sessions": int(env.get("GOVERNOR_LIVE_CAP", DEFAULT_POOLS["live_sessions"])),
            "gemini_qpm": int(env.get("GOVERNOR_GEMINI_QPM", DEFAULT_POOLS["gemini_qpm"])),
            "tts_qps": int(env.get("GOVERNOR_TTS_QPS", DEFAULT_POOLS["tts_qps"])),
        }
    )
