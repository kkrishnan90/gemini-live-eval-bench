"""Variance decomposition + trial-count sizing (realism plan G3).

Implements the EVA-Bench App H technique: split observed score variance of
trial results into

* **scenario** — how far scenario mean scores spread,
* **model×scenario interaction** — config-specific scenario difficulty
  beyond additive config + scenario effects,
* **residual** — within-cell (run-to-run) noise,

using a method-of-moments two-way estimate (expected mean squares with the
harmonic-mean cell size generalizing the balanced-design ``k``; reduces
exactly to the paper's balanced formulas). From the components it derives
the recommended **trials-per-cell k** so that the CI half-width of a
config-level score (averaged over J scenarios) hits a target width — paper
H.1/H.2 reasoning:

    SE²(k) = σ²_scenario/J + (σ²_int + σ²_residual)/(J·k),   half-width = z·SE

Input: JSON array or CSV of per-trial scores with ``config_id``,
``scenario_id``, ``score`` columns (``run_id`` accepted, informational).
Pure numpy/math; no network.

Usage::

    python scripts/variance_decomposition.py scores.csv --target-ci-width 0.05
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np


def load_scores(path: str | Path) -> list[dict[str, object]]:
    """Read JSON array or CSV rows with config_id/scenario_id/score."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    raw: list[dict[str, object]]
    if p.suffix.lower() == ".json" or text.lstrip().startswith("["):
        parsed = json.loads(text)
        if isinstance(parsed, dict):  # tolerate {"trials": [...]} wrappers
            parsed = next(v for v in parsed.values() if isinstance(v, list))
        raw = parsed
    else:
        with p.open(newline="", encoding="utf-8") as f:
            raw = list(csv.DictReader(f))
    rows = []
    for r in raw:
        try:
            rows.append(
                {
                    "run_id": r.get("run_id"),
                    "config_id": str(r["config_id"]),
                    "scenario_id": str(r["scenario_id"]),
                    "score": float(r["score"]),  # type: ignore[arg-type]
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SystemExit(f"error: bad score row {r!r}: {exc}") from exc
    if not rows:
        raise SystemExit("error: no score rows found")
    return rows


def decompose(rows: list[dict[str, object]]) -> dict[str, object]:
    """Method-of-moments variance components (all ≥ 0, clamped).

    Expected-mean-square estimators with the harmonic-mean cell size
    ``n_h = #cells / Σ(1/n_ij)`` standing in for the balanced ``k``::

        σ̂²_e   = MS_E
        σ̂²_int = max(0, (MS_int − MS_E) / n_h)
        σ̂²_scn = max(0, (MS_scn − MS_int) / (n_h · I))
        σ̂²_cfg = max(0, (MS_cfg − MS_int) / (n_h · J))

    On balanced designs ``n_h = k`` and these are exactly the paper's
    textbook formulas; unbalanced runs degrade gracefully via ``n_h``.
    """
    cells: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows:
        cells[(str(r["config_id"]), str(r["scenario_id"]))].append(float(r["score"]))
    configs = sorted({c for c, _ in cells})
    scenarios = sorted({s for _, s in cells})
    n_cfg, n_scn = len(configs), len(scenarios)
    x = np.array([v for vals in cells.values() for v in vals])
    N, mu = int(x.size), float(x.mean())

    # Residual: pooled within-cell variance = mean square error (σ̂²_e = MS_E).
    ss_within = sum(sum((v - np.mean(vals)) ** 2 for v in vals) for vals in cells.values())
    df_e = N - len(cells)
    ms_e = float(ss_within / df_e) if df_e > 0 else 0.0

    # Marginal means over observations.
    cfg_mean = {
        c: np.mean([v for (cc, _), vs in cells.items() if cc == c for v in vs] or [mu])
        for c in configs
    }
    scn_mean = {
        s: np.mean([v for (_, ss), vs in cells.items() if ss == s for v in vs] or [mu])
        for s in scenarios
    }
    cfg_n = {c: sum(len(cells[(c, s)]) for s in scenarios) for c in configs}
    scn_n = {s: sum(len(cells[(c, s)]) for c in configs) for s in scenarios}

    ms_cfg = (
        sum(cfg_n[c] * (float(cfg_mean[c]) - mu) ** 2 for c in configs) / (n_cfg - 1)
        if n_cfg > 1
        else 0.0
    )
    ms_scn = (
        sum(scn_n[s] * (float(scn_mean[s]) - mu) ** 2 for s in scenarios) / (n_scn - 1)
        if n_scn > 1
        else 0.0
    )
    ms_int = (
        sum(
            len(vals) * (float(np.mean(vals)) - float(cfg_mean[c]) - float(scn_mean[s]) + mu) ** 2
            for (c, s), vals in cells.items()
        )
        / ((n_cfg - 1) * (n_scn - 1))
        if n_cfg > 1 and n_scn > 1
        else 0.0
    )

    # Harmonic-mean cell size: equals k on balanced designs, so the
    # estimators below reduce EXACTLY to the paper's balanced formulas.
    n_h = len(cells) / sum(1.0 / len(v) for v in cells.values())

    s2_int = max(0.0, (ms_int - ms_e) / n_h) if n_cfg > 1 and n_scn > 1 else 0.0
    s2_scn = max(0.0, (ms_scn - ms_int) / (n_h * n_cfg)) if n_scn > 1 else 0.0
    s2_cfg = max(0.0, (ms_cfg - ms_int) / (n_h * n_scn)) if n_cfg > 1 else 0.0

    total = s2_scn + s2_cfg + s2_int + ms_e
    return {
        "n_trials": N,
        "configs": n_cfg,
        "scenarios": n_scn,
        "cells": len(cells),
        "grand_mean": mu,
        "variance": {
            "scenario": s2_scn,
            "model_x_scenario": s2_int,
            "config": s2_cfg,
            "residual": ms_e,
        },
        "shares": (
            {
                k: (v / total if total > 0 else 0.0)
                for k, v in {
                    "scenario": s2_scn,
                    "model_x_scenario": s2_int,
                    "config": s2_cfg,
                    "residual": ms_e,
                }.items()
            }
        ),
    }


def recommended_k(
    result: dict[str, object], target_ci_width: float, confidence: float
) -> tuple[int | None, int]:
    """Trials-per-cell k hitting the target CI half-width, plus min scenarios.

    Returns ``(k, j_floor)``; ``k is None`` signals infeasible with the
    observed scenario count — ``j_floor`` scenarios would be needed even
    with infinite trials per cell.
    """
    var = result["variance"]
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    se_target_sq = (target_ci_width / z) ** 2
    j = max(1, int(result["scenarios"]))
    a = float(var["scenario"]) / j
    b = (float(var["model_x_scenario"]) + float(var["residual"])) / j
    if a >= se_target_sq:
        j_floor = max(j, int(np.ceil(float(var["scenario"]) * z**2 / target_ci_width**2)))
        return None, j_floor
    return max(1, int(np.ceil(b / (se_target_sq - a)))), j


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scores", help="JSON array or CSV of trial scores")
    parser.add_argument("--target-ci-width", type=float, default=0.05)
    parser.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args(argv)

    result = decompose(load_scores(args.scores))
    shares = result.pop("shares")  # type: ignore[union-attr]
    print(
        f"trials={result['n_trials']} configs={result['configs']} "
        f"scenarios={result['scenarios']} cells={result['cells']}"
    )
    print(f"grand mean score: {result['grand_mean']:.4f}\n")
    print(f"{'component':<22}{'sigma^2':>12}{'share':>10}")
    labels = [
        ("scenario", "scenario"),
        ("interaction", "model_x_scenario"),
        ("config", "config"),
        ("residual", "residual"),
    ]
    for label, key in labels:
        print(f"{label:<22}{result['variance'][key]:>12.6f}{100 * shares[key]:>9.1f}%")

    k, j_floor = recommended_k(result, args.target_ci_width, args.confidence)
    print(f"\ntarget CI ±{args.target_ci_width} at {args.confidence:.0%}:")
    if k is None:
        print(
            f"  INFEASIBLE with {result['scenarios']} scenarios — need ≥{j_floor} scenarios (any k)"
        )
    else:
        print(
            f"  recommended trials-per-cell k = {k} "
            f"(≈{k * result['configs']} trials per config over "
            f"{result['scenarios']} scenarios)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
