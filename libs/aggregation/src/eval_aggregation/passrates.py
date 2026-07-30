"""pass@1 / pass@k / pass^k + cluster-bootstrap CIs (spec §10, task 9.2).

Exact spec formulas over N scenarios × k trials of per-trial binary passes:

- **pass@1**  = fraction of ALL T = Σᵢ kᵢ trials that pass (trial-weighted mean).
- **pass@k**  = fraction of scenarios where ≥1 of that scenario's k trials
  passes (any-of-k per scenario, averaged over scenarios).
- **pass^k**  = mean over scenarios of p̂ᵢ^{kᵢ}, where p̂ᵢ is scenario *i*'s
  per-trial pass rate — the probability of passing all k independent attempts.
- **reliability gap** = pass@k − pass^k (the §10 headline number).

Ragged-k policy: a scenario with fewer valid trials (reruns capped, trials
still in flight) uses ITS OWN kᵢ in both the any-of and the p̂ᵢ^{kᵢ} terms.
This keeps every scenario in the average at its honest evidence level rather
than dropping it or imputing missing trials; the report carries ``k`` (the
modal/target k) plus ``ragged=True`` when scenarios disagree so the UI can
flag it. FailedInfra trials are *run health*, never quality evidence — they
are EXCLUDED before any computation (see :func:`passes_by_scenario`).

Bootstrap 95% CIs resample at the SCENARIO level (cluster bootstrap): the k
trials of one scenario share the scenario's difficulty, persona and ground
truth, so they are not independent draws — resampling individual trials
would understate variance and produce over-tight CIs. Resampling whole
scenarios with replacement preserves the within-scenario correlation
structure. Default 10,000 resamples (spec §10); the RNG is an explicit
seeded parameter so tests are deterministic (tests use 2,000).
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any

from eval_schemas import TrialState

from .thresholds import ThresholdSet, recompute

__all__ = ["PassRateReport", "compute_pass_rates", "passes_by_scenario"]


@dataclass(frozen=True)
class PassRateReport:
    """pass@1/@k/^k (+ gap) with optional cluster-bootstrap 95% CIs."""

    pass_at_1: float
    pass_at_k: float
    pass_hat_k: float
    reliability_gap: float
    n_scenarios: int
    n_trials: int
    k: int  # target/modal k (per-scenario k_i may differ when ragged)
    ragged: bool
    ci: dict[str, tuple[float, float]] | None = None  # stat -> (lo, hi)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass@1": self.pass_at_1,
            "pass@k": self.pass_at_k,
            "pass^k": self.pass_hat_k,
            "reliability_gap": self.reliability_gap,
            "n_scenarios": self.n_scenarios,
            "n_trials": self.n_trials,
            "k": self.k,
            "ragged": self.ragged,
            "ci": {name: list(bounds) for name, bounds in self.ci.items()} if self.ci else None,
        }


def passes_by_scenario(
    trials: Iterable[Any],
    dimension: str,
    thresholds: ThresholdSet | Mapping[str, float] | None = None,
) -> dict[str, list[bool]]:
    """Group per-trial dimension passes by scenario, from TrialRow-like rows.

    Policy (documented in the module docstring): trials in ``failed_infra``
    are excluded BEFORE computation, as are trials without raw scores or
    whose scores cannot decide the dimension (e.g. mid-pipeline). Raw scores
    are read through :func:`eval_aggregation.thresholds.recompute` — never
    mutated.
    """
    rows = list(trials)
    kept = []
    for row in rows:
        state = row.get("state") if isinstance(row, Mapping) else getattr(row, "state", None)
        if state is not None and TrialState(state) == TrialState.FAILED_INFRA:
            continue
        kept.append(row)
    grouped: dict[str, list[bool]] = {}
    for record in recompute(kept, thresholds):
        passed = record[dimension]
        if passed is None:
            continue  # unscored / undecidable: no evidence either way
        grouped.setdefault(str(record["scenario_id"]), []).append(bool(passed))
    return grouped


# ------------------------------------------------------------------ formulas


def _stats(groups: Sequence[Sequence[bool]]) -> tuple[float, float, float]:
    """(pass@1, pass@k, pass^k) over per-scenario pass lists (exact formulas)."""
    total = sum(len(g) for g in groups)
    p1 = sum(sum(g) for g in groups) / total
    pk = sum(1 for g in groups if any(g)) / len(groups)
    phk = sum((sum(g) / len(g)) ** len(g) for g in groups) / len(groups)
    return p1, pk, phk


def _percentile_ci(samples: list[float], level: float = 0.95) -> tuple[float, float]:
    xs = sorted(samples)
    n = len(xs)
    lo_idx = int(((1.0 - level) / 2.0) * (n - 1))
    hi_idx = int((1.0 - (1.0 - level) / 2.0) * (n - 1))
    return xs[lo_idx], xs[hi_idx]


def compute_pass_rates(
    scenario_passes: Mapping[str, Sequence[bool]],
    *,
    bootstrap_resamples: int = 10_000,
    seed: int | None = None,
    ci_level: float = 0.95,
) -> PassRateReport:
    """Compute pass@1/@k/^k (+ reliability gap) with optional bootstrap CIs.

    ``scenario_passes`` maps scenario_id -> list of per-trial pass booleans
    (FailedInfra already excluded — see :func:`passes_by_scenario`). Pass
    ``bootstrap_resamples=0`` to skip CIs. ``seed`` feeds a private
    ``random.Random`` so identical inputs + seed give identical CIs.
    """
    if not scenario_passes:
        raise ValueError("no scenarios with valid trials — nothing to aggregate")
    groups = [list(v) for v in scenario_passes.values()]
    if any(len(g) == 0 for g in groups):
        raise ValueError("scenario with zero valid trials must be dropped by the caller")

    p1, pk, phk = _stats(groups)
    ks = [len(g) for g in groups]
    k = int(median(ks))
    report = PassRateReport(
        pass_at_1=p1,
        pass_at_k=pk,
        pass_hat_k=phk,
        reliability_gap=pk - phk,
        n_scenarios=len(groups),
        n_trials=sum(ks),
        k=k,
        ragged=len(set(ks)) > 1,
    )
    if bootstrap_resamples <= 0:
        return report

    rng = random.Random(seed)
    n = len(groups)
    samples: dict[str, list[float]] = {"pass@1": [], "pass@k": [], "pass^k": [], "gap": []}
    for _ in range(bootstrap_resamples):
        resampled = [groups[rng.randrange(n)] for _ in range(n)]
        b1, bk, bhk = _stats(resampled)
        samples["pass@1"].append(b1)
        samples["pass@k"].append(bk)
        samples["pass^k"].append(bhk)
        samples["gap"].append(bk - bhk)
    ci = {name: _percentile_ci(vals, ci_level) for name, vals in samples.items()}
    return PassRateReport(
        pass_at_1=p1,
        pass_at_k=pk,
        pass_hat_k=phk,
        reliability_gap=pk - phk,
        n_scenarios=len(groups),
        n_trials=sum(ks),
        k=k,
        ragged=len(set(ks)) > 1,
        ci=ci,
    )
