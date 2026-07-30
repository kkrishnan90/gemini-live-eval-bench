"""Regeneration bookkeeping (spec §8): rerun cap 3 → FailedInfra.

Pure decision function over a trial row (anything exposing ``rerun_count``:
an ORM row, an ``eval_schemas.Trial``, or a plain dict).
"""

from __future__ import annotations

from typing import Any, Literal

__all__ = ["RERUN_CAP", "next_action"]

#: §8: "Cap regeneration at 3 attempts; a trial that exhausts the cap is
#: recorded as FailedInfra and excluded from scores."
RERUN_CAP = 3

Action = Literal["requeue", "failed_infra"]


def _rerun_count(trial_row: Any) -> int:
    if isinstance(trial_row, dict):
        return int(trial_row.get("rerun_count", 0))
    return int(getattr(trial_row, "rerun_count", 0))


def next_action(trial_row: Any, *, cap: int = RERUN_CAP) -> Action:
    """What to do with a gate-failed trial: requeue, or give up at the cap.

    ``rerun_count`` counts *completed* reruns; a trial whose gate just failed
    may be regenerated while ``rerun_count < cap``.
    """
    return "requeue" if _rerun_count(trial_row) < cap else "failed_infra"
