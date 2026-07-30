"""Run-health snapshot (§12 live monitor): states, rerun rate, DLQ, headroom.

FailedInfra and rerun rate are *run health*, never quality metrics — this
module is what the monitor reads. DLQ depth needs the monitoring API (or an
emulator-side peek); it is reported as ``None`` unless a probe is injected.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from .db import TrialStore
from .governor import Governor

__all__ = ["run_health"]


async def run_health(
    store: TrialStore,
    run_id: str,
    *,
    governor: Governor | None = None,
    dlq_depth_probe: Callable[[], Awaitable[int | None]] | None = None,
) -> dict[str, Any]:
    """Snapshot: per-state counts, rerun rate, failed_infra, DLQ, headroom."""
    counters = await store.run_counters(run_id)
    dlq_depth: int | None = None
    if dlq_depth_probe is not None:
        dlq_depth = await dlq_depth_probe()
    return {
        "run_id": run_id,
        **counters,
        "dlq_depth": dlq_depth,
        "governor": governor.headroom() if governor is not None else None,
    }
