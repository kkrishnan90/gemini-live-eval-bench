"""Threshold engine (spec §10, task 9.1).

Each metric gets a pass threshold τ; a trial passes a dimension only if
EVERY metric in that dimension clears its threshold. Defaults come from
:data:`eval_schemas.DEFAULT_THRESHOLDS` (the pinned EVA-Bench calibration);
deployments override per run. Changing thresholds RECOMPUTES aggregates from
stored raw scores — raw scores are immutable, and every function here is
pure over its inputs (nothing is ever mutated).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from eval_judges.scoring import (
    EVA_A_METRICS,
    EVA_S_METRICS,
    EVA_X_METRICS,
    passes_eva_a,
    passes_eva_s,
    passes_eva_x,
)
from eval_schemas import DEFAULT_THRESHOLDS

__all__ = ["ALL_METRICS", "ThresholdSet", "recompute"]

#: All thresholded metrics, in dimension order (EVA-A, EVA-X, EVA-S).
ALL_METRICS: tuple[str, ...] = EVA_A_METRICS + EVA_X_METRICS + EVA_S_METRICS


@dataclass(frozen=True)
class ThresholdSet:
    """An immutable per-metric threshold table (defaults + per-run overrides)."""

    values: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType(dict(DEFAULT_THRESHOLDS))
    )

    @classmethod
    def default(cls) -> ThresholdSet:
        return cls()

    @classmethod
    def with_overrides(cls, overrides: Mapping[str, float] | None) -> ThresholdSet:
        """Defaults overlaid with ``overrides``; unknown metric keys rejected."""
        table = dict(DEFAULT_THRESHOLDS)
        for key, tau in (overrides or {}).items():
            if key not in table:
                raise KeyError(f"unknown metric {key!r} (known: {sorted(table)})")
            table[key] = float(tau)
        return cls(values=MappingProxyType(table))

    # ------------------------------------------------------------ application

    def apply(self, scores: Mapping[str, float]) -> dict[str, bool]:
        """Per-metric pass booleans: ``{metric: score >= tau}``.

        Only metrics present in ``scores`` (and thresholded) are reported;
        ``None`` scores are treated as absent. ``scores`` is never mutated.
        """
        out: dict[str, bool] = {}
        for metric in ALL_METRICS:
            value = scores.get(metric)
            if value is None:
                continue
            out[metric] = float(value) >= self.values.get(metric, 0.0)
        return out

    def passes_eva_a(self, scores: Mapping[str, float]) -> bool:
        return passes_eva_a(_drop_nones(scores), self.values)

    def passes_eva_x(self, scores: Mapping[str, float]) -> bool:
        return passes_eva_x(_drop_nones(scores), self.values)

    def passes_eva_s(self, scores: Mapping[str, float]) -> bool:
        return passes_eva_s(_drop_nones(scores), self.values)

    def dimension_passes(self, scores: Mapping[str, float]) -> dict[str, bool]:
        """``{"eva_a": bool, "eva_x": bool, "eva_s": bool}`` via :mod:`eval_judges.scoring`."""
        out = {
            "eva_a": self.passes_eva_a(scores),
            "eva_x": self.passes_eva_x(scores),
        }
        if "adversarial_robustness" in scores:
            out["eva_s"] = self.passes_eva_s(scores)
        return out


def _drop_nones(scores: Mapping[str, Any]) -> dict[str, float]:
    """Copy of ``scores`` without ``None`` values (TrialScores dumps carry them).

    A metric scored ``None`` is *absent* evidence; :func:`passes_eva_a`/``_x``
    then raise ``KeyError`` (handled by :func:`recompute` as ``None`` pass).
    """
    return {k: v for k, v in scores.items() if isinstance(v, int | float)}


def _scores_of(trial: Any) -> Mapping[str, float] | None:
    """Extract the raw-score mapping from a TrialRow-like object (dict or attr)."""
    if isinstance(trial, Mapping):
        return trial.get("scores")
    return getattr(trial, "scores", None)


def _field(trial: Any, name: str) -> Any:
    if isinstance(trial, Mapping):
        return trial.get(name)
    return getattr(trial, name, None)


def recompute(
    trials: Sequence[Any],
    thresholds: ThresholdSet | Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Recompute per-trial dimension passes from immutable raw scores.

    ``trials`` are TrialRow-like (mappings or objects with ``trial_id`` /
    ``scenario_id`` / ``scores``). Trials without scores yield ``eva_a`` /
    ``eva_x`` of ``None``. Pure: raw score objects are read, never written —
    the returned records are freshly allocated.
    """
    if thresholds is None:
        tset = ThresholdSet.default()
    elif isinstance(thresholds, ThresholdSet):
        tset = thresholds
    else:
        tset = ThresholdSet.with_overrides(thresholds)

    out: list[dict[str, Any]] = []
    for trial in trials:
        scores = _scores_of(trial)
        record: dict[str, Any] = {
            "trial_id": _field(trial, "trial_id"),
            "scenario_id": _field(trial, "scenario_id"),
            "eva_a": None,
            "eva_x": None,
            "eva_s": None,
            "metrics": None,
        }
        if scores is not None:
            record["metrics"] = tset.apply(scores)
            try:
                record["eva_a"] = tset.passes_eva_a(scores)
            except KeyError:
                record["eva_a"] = None
            try:
                record["eva_x"] = tset.passes_eva_x(scores)
            except KeyError:
                record["eva_x"] = None
            try:
                record["eva_s"] = tset.passes_eva_s(scores)
            except KeyError:
                record["eva_s"] = None
        out.append(record)
    return out
