"""Perturbation delta statistics (spec §10 trailing paragraph, task 9.3).

Effects are reported as PAIRED per-scenario deltas: the same fixed scenario
subset runs under clean and under each perturbed condition, so for scenario
*i* the delta is ``perturbed_i − clean_i`` (per-scenario pass rate or any
per-scenario metric). Pairing cancels scenario-difficulty variance.

Significance: a sign-flip permutation test — under H₀ (no effect) each
paired delta is symmetric around 0, so flipping signs uniformly at random
generates the null distribution of the mean delta. Two-sided p with the
standard +1 smoothing: ``p = (1 + #{|mean_perm| ≥ |mean_obs|}) / (flips + 1)``.
10,000 flips by default, seeded RNG for reproducibility.

Multiple comparisons: the config × metric × condition grid is exactly where
uncorrected testing manufactures findings, so raw p-values are adjusted with
Holm–Bonferroni across ALL cells of one report: sort p ascending, adjusted
p₍ᵢ₎ = max over j ≤ i of min(1, (m − j)·p₍ⱼ₎) (0-based j), significant ⇔
p_adjusted ≤ α.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["DeltaCell", "DeltaReport", "holm_bonferroni", "perturbation_deltas", "sign_flip_test"]


@dataclass(frozen=True)
class DeltaCell:
    """One cell of the config × metric × condition grid."""

    mean_delta: float
    p_raw: float
    p_adjusted: float
    significant: bool
    n_pairs: int
    deltas: tuple[float, ...] = field(repr=False, default=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_delta": self.mean_delta,
            "p_raw": self.p_raw,
            "p_adjusted": self.p_adjusted,
            "significant": self.significant,
            "n_pairs": self.n_pairs,
        }


@dataclass(frozen=True)
class DeltaReport:
    """Holm–Bonferroni-adjusted delta grid."""

    cells: dict[str, DeltaCell]
    alpha: float
    n_permutations: int
    seed: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "n_permutations": self.n_permutations,
            "seed": self.seed,
            "cells": {key: cell.to_dict() for key, cell in self.cells.items()},
        }


def sign_flip_test(
    deltas: list[float],
    *,
    n_permutations: int = 10_000,
    rng: random.Random,
) -> float:
    """Two-sided sign-flip permutation p-value for mean(deltas) ≠ 0."""
    if not deltas:
        return 1.0
    n = len(deltas)
    observed = abs(sum(deltas) / n)
    if observed == 0.0:
        return 1.0
    hits = 0
    for _ in range(n_permutations):
        s = 0.0
        for d in deltas:
            s += d if rng.random() < 0.5 else -d
        if abs(s / n) >= observed:
            hits += 1
    return (1 + hits) / (n_permutations + 1)


def holm_bonferroni(p_raw: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    items = sorted(p_raw.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(items):
        candidate = min(1.0, (m - rank) * p)
        running_max = max(running_max, candidate)
        adjusted[key] = running_max
    return adjusted


def perturbation_deltas(
    clean: Mapping[str, float] | Mapping[str, Mapping[str, float]],
    perturbed_by_condition: Mapping[str, Mapping[str, float]],
    alpha: float = 0.05,
    *,
    n_permutations: int = 10_000,
    seed: int | None = 0,
) -> DeltaReport:
    """Paired per-scenario clean-vs-condition deltas with corrected p-values.

    ``perturbed_by_condition`` maps a cell key (any grid coordinate the
    caller encodes — e.g. ``"cfgA:eva_a:noise-10db"``) to that cell's
    per-scenario values ``{scenario_id: value}``. ``clean`` is either a
    single shared baseline ``{scenario_id: value}``, or a per-cell mapping
    ``{cell_key: {scenario_id: value}}`` (needed when cells span configs or
    metrics, whose clean baselines differ). Deltas pair on scenario ids
    present on BOTH sides; unmatched scenarios are dropped from that cell.

    Holm–Bonferroni is applied across every cell in this one call — pass
    the full config × metric × condition grid at once (spec §10).
    """
    per_cell_clean = bool(clean) and all(isinstance(v, Mapping) for v in clean.values())

    deltas_by_cell: dict[str, list[float]] = {}
    for cell_key, perturbed in perturbed_by_condition.items():
        if per_cell_clean:
            baseline = clean.get(cell_key)  # type: ignore[assignment]
            if baseline is None:
                raise KeyError(f"no clean baseline for cell {cell_key!r}")
        else:
            baseline = clean
        shared = sorted(set(baseline) & set(perturbed))
        deltas_by_cell[cell_key] = [float(perturbed[s]) - float(baseline[s]) for s in shared]

    rng = random.Random(seed)
    p_raw = {
        key: sign_flip_test(deltas, n_permutations=n_permutations, rng=rng)
        for key, deltas in deltas_by_cell.items()
    }
    p_adj = holm_bonferroni(p_raw)

    cells = {
        key: DeltaCell(
            mean_delta=(sum(deltas) / len(deltas)) if deltas else 0.0,
            p_raw=p_raw[key],
            p_adjusted=p_adj[key],
            significant=p_adj[key] <= alpha,
            n_pairs=len(deltas),
            deltas=tuple(deltas),
        )
        for key, deltas in deltas_by_cell.items()
    }
    return DeltaReport(cells=cells, alpha=alpha, n_permutations=n_permutations, seed=seed)
