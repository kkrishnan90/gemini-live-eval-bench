"""Concurrency governor (§5.1): named capacity pools, awaited not autoscaled.

"The governor, not autoscaling, is the true throttle" — Vertex allows up to
1,000 concurrent Live sessions, but Live sessions, Gemini text QPM and TTS
QPS are shared with judges and generation. Each pool is an async token
bucket (semaphore semantics); callers hold a slot for the duration of the
governed operation:

    async with governor.slot("live_sessions"):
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
    "live_sessions": 3,
    "gemini_qpm": 60,
    "tts_qps": 10,
}


class Governor:
    """Named async token-bucket pools with headroom gauges."""

    def __init__(self, caps: dict[str, int] | None = None) -> None:
        caps = dict(caps if caps is not None else DEFAULT_POOLS)
        for name, cap in caps.items():
            if cap < 1:
                raise ValueError(f"pool {name!r}: cap must be >= 1, got {cap}")
        self._caps = caps
        self._semaphores = {name: asyncio.Semaphore(cap) for name, cap in caps.items()}
        self._in_use = dict.fromkeys(caps, 0)

    @property
    def pools(self) -> dict[str, int]:
        return dict(self._caps)

    @asynccontextmanager
    async def slot(self, pool: str) -> AsyncIterator[None]:
        """Acquire one slot in ``pool`` for the duration of the block."""
        sem = self._semaphores[pool]  # KeyError on unknown pool: config bug
        await sem.acquire()
        self._in_use[pool] += 1
        try:
            yield
        finally:
            self._in_use[pool] -= 1
            sem.release()

    def headroom(self) -> dict[str, dict[str, int | float]]:
        """Monitoring gauges: capacity / in-use / free / utilisation per pool."""
        return {
            name: {
                "capacity": cap,
                "in_use": self._in_use[name],
                "free": cap - self._in_use[name],
                "utilization": self._in_use[name] / cap,
            }
            for name, cap in self._caps.items()
        }


def governor_from_env(env: dict[str, str] | None = None) -> Governor:
    """Build a governor from GOVERNOR_* env vars (local default cap 3)."""
    env = env if env is not None else dict(os.environ)
    return Governor(
        {
            "live_sessions": int(env.get("GOVERNOR_LIVE_CAP", DEFAULT_POOLS["live_sessions"])),
            "gemini_qpm": int(env.get("GOVERNOR_GEMINI_QPM", DEFAULT_POOLS["gemini_qpm"])),
            "tts_qps": int(env.get("GOVERNOR_TTS_QPS", DEFAULT_POOLS["tts_qps"])),
        }
    )
