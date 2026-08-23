"""Glue between stored trial rows and the eval-aggregation engine.

Cells are (agent_config_id × condition) with ``condition = perturbation_id
or "clean"``; each cell reports both dimensions (EVA-A / EVA-X) as
pass@1/@k/^k + reliability gap + cluster-bootstrap CIs (§10). Raw scores
are only ever read (through ``eval_aggregation.recompute``), never written.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from eval_aggregation import (
    ThresholdSet,
    compute_pass_rates,
    passes_by_scenario,
    perturbation_deltas,
)

__all__ = [
    "SeriesIdentityError",
    "build_deltas",
    "build_results",
    "condition_of",
    "validate_series_identity",
]

DIMENSIONS = ("eva_a", "eva_x", "eva_s")
CLEAN = "clean"


class SeriesIdentityError(ValueError):
    """An aggregate would silently mix or misattribute instrument series."""


def _trial_series_key(row: Mapping[str, Any]) -> str | None:
    usage = row.get("usage")
    if not isinstance(usage, Mapping):
        return None
    evidence = usage.get("condition_evidence")
    if not isinstance(evidence, Mapping):
        return None
    key = evidence.get("instrument_series_key")
    return str(key) if key is not None else None


def validate_series_identity(
    rows: Sequence[Mapping[str, Any]], expected_series_key: str | None
) -> None:
    """Fail closed on keyed/unkeyed or mixed-series executed trial rows.

    Rows without usage have not executed and carry no evidence to aggregate.
    Historical runs remain readable only when the run and every executed row
    are consistently unkeyed.
    """

    executed = [row for row in rows if isinstance(row.get("usage"), Mapping)]
    observed = {_trial_series_key(row) for row in executed}
    if expected_series_key is None:
        if observed - {None}:
            raise SeriesIdentityError("unkeyed run contains keyed trial evidence")
        return
    mismatched = [
        str(row.get("trial_id", "<unknown>"))
        for row in executed
        if _trial_series_key(row) != expected_series_key
    ]
    if mismatched:
        raise SeriesIdentityError(
            "trial evidence does not match the run instrument series: "
            + ", ".join(sorted(mismatched))
        )


def condition_of(row: Mapping[str, Any]) -> str:
    return row.get("perturbation_id") or CLEAN


def _cells(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], list[Mapping[str, Any]]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["agent_config_id"]), condition_of(row)), []).append(row)
    return grouped


def build_results(
    trial_rows: Sequence[Mapping[str, Any]],
    thresholds: Mapping[str, float] | ThresholdSet | None,
    *,
    resamples: int = 10_000,
    seed: int | None = 0,
    expected_series_key: str | None = None,
) -> list[dict[str, Any]]:
    """Per-cell aggregates: ``[{agent_config_id, condition, eva_a, eva_x}]``."""
    validate_series_identity(trial_rows, expected_series_key)
    out: list[dict[str, Any]] = []
    for (config_id, condition), rows in sorted(_cells(trial_rows).items()):
        cell: dict[str, Any] = {"agent_config_id": config_id, "condition": condition}
        for dim in DIMENSIONS:
            grouped = passes_by_scenario(rows, dim, thresholds)
            if not grouped:
                cell[dim] = None  # nothing scored yet in this cell
                continue
            report = compute_pass_rates(grouped, bootstrap_resamples=resamples, seed=seed)
            cell[dim] = report.to_dict()
        out.append(cell)
    return out


def build_deltas(
    trial_rows: Sequence[Mapping[str, Any]],
    thresholds: Mapping[str, float] | ThresholdSet | None,
    *,
    alpha: float = 0.05,
    n_permutations: int = 10_000,
    seed: int | None = 0,
    expected_series_key: str | None = None,
) -> dict[str, Any]:
    """Perturbation DeltaReport across the config × dimension × condition grid.

    Per cell ``"{config}:{dimension}:{condition}"``: paired per-scenario
    pass-rate deltas vs that config's clean baseline, sign-flip permutation
    p-values, Holm–Bonferroni adjusted across the WHOLE grid (§10).
    """
    validate_series_identity(trial_rows, expected_series_key)
    per_scenario_rate: dict[tuple[str, str, str], dict[str, float]] = {}
    for (config_id, condition), rows in _cells(trial_rows).items():
        for dim in DIMENSIONS:
            grouped = passes_by_scenario(rows, dim, thresholds)
            if grouped:
                per_scenario_rate[(config_id, dim, condition)] = {
                    scenario: sum(passes) / len(passes) for scenario, passes in grouped.items()
                }

    clean_by_cell: dict[str, dict[str, float]] = {}
    perturbed_by_cell: dict[str, dict[str, float]] = {}
    for (config_id, dim, condition), rates in sorted(per_scenario_rate.items()):
        if condition == CLEAN:
            continue
        baseline = per_scenario_rate.get((config_id, dim, CLEAN))
        if baseline is None:
            continue  # no clean arm for this config -> nothing to pair against
        key = f"{config_id}:{dim}:{condition}"
        clean_by_cell[key] = baseline
        perturbed_by_cell[key] = rates

    if not perturbed_by_cell:
        return {"alpha": alpha, "n_permutations": n_permutations, "seed": seed, "cells": {}}
    report = perturbation_deltas(
        clean_by_cell,
        perturbed_by_cell,
        alpha=alpha,
        n_permutations=n_permutations,
        seed=seed,
    )
    return report.to_dict()
