"""Run artifact (Appendix B ``Run``)."""

from typing import Any

from pydantic import Field

from ._base import StrictModel

#: EVA-Bench calibrated default pass thresholds (§10) per metric.
DEFAULT_THRESHOLDS: dict[str, float] = {
    "task_completion": 1.0,
    "faithfulness": 0.5,
    "speech_fidelity": 0.95,
    "turn_taking": 0.8,
    "progression": 0.5,
    "conciseness": 0.5,
    "tonality": 0.7,
    "fcsr": 0.9,
    "instruction_following": 0.85,
    "adversarial_robustness": 0.9,
    "context_retention": 0.8,
}


class RunEstimates(StrictModel):
    """Pre-launch estimates shown in the run designer."""

    trials: int = 0
    cost_usd: float = 0.0
    wall_clock_minutes: float | None = None


class RunActuals(StrictModel):
    """Post-run actuals."""

    trials: int = 0
    cost_usd: float = 0.0
    rerun_rate: float | None = None
    failed_infra: int = 0


class PassRates(StrictModel):
    """Aggregate pass statistics for one metric family (eva_a, eva_x, or eva_s)."""

    pass_at_1: float | None = Field(default=None, alias="pass@1")
    pass_at_k: float | None = Field(default=None, alias="pass@k")
    pass_hat_k: float | None = Field(default=None, alias="pass^k")
    ci: list[float] | None = None  # [low, high]

    model_config = {"populate_by_name": True, "extra": "forbid"}


class Aggregate(StrictModel):
    """Aggregates for one (agent_config x condition) cell."""

    agent_config_id: str
    condition: str  # "clean" or a perturbation id
    eva_a: PassRates = Field(default_factory=PassRates)
    eva_x: PassRates = Field(default_factory=PassRates)
    eva_s: PassRates = Field(default_factory=PassRates)


class Run(StrictModel):
    """One evaluation run (Appendix B ``Run``)."""

    run_id: str
    agent_config_ids: list[str]
    scenario_set: list[str] = Field(default_factory=list)
    perturbations: list[str] = Field(default_factory=list)
    k_clean: int = 5
    k_perturbed: int = 3
    thresholds: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    estimates: RunEstimates = Field(default_factory=RunEstimates)
    actuals: RunActuals | None = None
    aggregates: list[Aggregate] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
