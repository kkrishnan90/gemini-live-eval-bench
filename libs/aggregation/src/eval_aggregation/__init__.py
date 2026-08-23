"""eval-aggregation: thresholds, pass@1/@k/^k, delta stats, cost model (§10/§15)."""

from .costmodel import (
    AUDIO_TOKENS_PER_SECOND,
    DEFAULT_RATES,
    CostEstimate,
    CostReconciliation,
    RateCard,
    estimate_run,
    per_simulator_live_tokens,
    per_trial_tokens,
    reconcile,
)
from .passrates import PassRateReport, compute_pass_rates, passes_by_scenario
from .perturbdelta import (
    DeltaCell,
    DeltaReport,
    holm_bonferroni,
    perturbation_deltas,
    sign_flip_test,
)
from .thresholds import ALL_METRICS, ThresholdSet, recompute

__all__ = [
    "ALL_METRICS",
    "AUDIO_TOKENS_PER_SECOND",
    "DEFAULT_RATES",
    "CostEstimate",
    "CostReconciliation",
    "DeltaCell",
    "DeltaReport",
    "PassRateReport",
    "RateCard",
    "ThresholdSet",
    "compute_pass_rates",
    "estimate_run",
    "holm_bonferroni",
    "passes_by_scenario",
    "per_simulator_live_tokens",
    "per_trial_tokens",
    "perturbation_deltas",
    "reconcile",
    "recompute",
    "sign_flip_test",
]
