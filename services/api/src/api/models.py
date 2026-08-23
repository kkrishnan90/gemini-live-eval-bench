"""Pydantic response/request models for every API route (OpenAPI-served)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from eval_schemas import AgentConfig, Run, Scenario
from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "AgentConfigEnvelope",
    "ArtifactLinksResponse",
    "CellResult",
    "CostEstimateModel",
    "DeltaCellModel",
    "DeltasResponse",
    "GenerateScenariosRequest",
    "GenerationJobStatus",
    "GenerationKickoffResponse",
    "HealthResponse",
    "PassRatesOut",
    "RecomputeRequest",
    "RecomputeResponse",
    "ResultsResponse",
    "ReviewRequest",
    "RunCreateRequest",
    "RunCreatedResponse",
    "RunDetail",
    "RunSummary",
    "ScenarioEnvelope",
    "TrialDetail",
    "TrialPassRecord",
]


class PassRatesOut(BaseModel):
    """pass@1/@k/^k + reliability gap + per-stat 95% CIs for one dimension."""

    model_config = ConfigDict(populate_by_name=True)

    pass_at_1: float = Field(alias="pass@1")
    pass_at_k: float = Field(alias="pass@k")
    pass_hat_k: float = Field(alias="pass^k")
    reliability_gap: float
    n_scenarios: int
    n_trials: int
    k: int
    ragged: bool
    ci: dict[str, list[float]] | None = None


class CellResult(BaseModel):
    agent_config_id: str
    condition: str  # "clean" or a perturbation id
    eva_a: PassRatesOut | None = None
    eva_x: PassRatesOut | None = None
    eva_s: PassRatesOut | None = None


class ResultsResponse(BaseModel):
    run_id: str
    instrument_series_key: str | None = None
    thresholds: dict[str, float]
    resamples: int
    seed: int
    cells: list[CellResult]


class DeltaCellModel(BaseModel):
    mean_delta: float
    p_raw: float
    p_adjusted: float
    significant: bool
    n_pairs: int


class DeltasResponse(BaseModel):
    run_id: str
    instrument_series_key: str | None = None
    alpha: float
    n_permutations: int
    seed: int | None = None
    cells: dict[str, DeltaCellModel]


class CostEstimateModel(BaseModel):
    trials: int
    expected_trials: float
    total_minutes: float
    billed_input_tokens_per_trial: float
    output_tokens_per_trial: float
    live_usd: float
    sim_usd: float
    judge_usd: float
    total_usd: float
    simulator_backend: Literal["gemini_tts", "gemini_live_native"] = "gemini_tts"
    simulator_billed_input_tokens_per_trial: float = 0.0
    simulator_output_tokens_per_trial: float = 0.0


class RunCreateRequest(BaseModel):
    """Wrapper form of the POST /runs body: the Run plus (optionally) the
    full AgentConfigs it references, upserted transactionally before fan-out
    so the run designer can submit everything in one call. A bare ``Run``
    body remains accepted for backwards compatibility."""

    run: Run
    agent_configs: list[AgentConfig] = Field(default_factory=list)
    launch: bool = False
    avg_minutes: float = 4.0  # feeds the §15 estimator


class RunCreatedResponse(BaseModel):
    run_id: str
    trials_planned: int
    launched: bool
    estimate: CostEstimateModel


class RunSummary(BaseModel):
    run_id: str
    created_at: datetime
    states: dict[str, int]
    trials: int
    rerun_rate: float
    failed_infra: int


class RunDetail(BaseModel):
    run_id: str
    created_at: datetime
    payload: Run
    states: dict[str, int]
    trials: int
    rerun_rate: float
    failed_infra: int
    aggregates: list[CellResult] | None = None


class RecomputeRequest(BaseModel):
    """Threshold overrides; recompute from stored raw scores (§10 —
    raw scores are immutable and are never written)."""

    overrides: dict[str, float] = Field(default_factory=dict)
    persist: bool = True  # store the new thresholds on the run payload
    resamples: int = 1_000
    seed: int = 0


class TrialPassRecord(BaseModel):
    trial_id: str
    scenario_id: str
    eva_a: bool | None = None
    eva_x: bool | None = None
    eva_s: bool | None = None
    metrics: dict[str, bool] | None = None


class RecomputeResponse(BaseModel):
    run_id: str
    instrument_series_key: str | None = None
    thresholds: dict[str, float]
    persisted: bool
    per_trial: list[TrialPassRecord]
    cells: list[CellResult]


class TrialDetail(BaseModel):
    trial_id: str
    run_id: str
    scenario_id: str
    agent_config_id: str
    perturbation_id: str | None = None
    condition: str
    trial_index: int
    state: str
    rerun_count: int
    end_reason: str | None = None
    resumed: bool
    artifacts: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None
    gate: dict[str, Any] | None = None  # gate_report.json incl. judge details
    scores: dict[str, Any] | None = None  # raw scores + rationales (immutable)
    updated_at: datetime


class ArtifactLinksResponse(BaseModel):
    trial_id: str
    links: dict[str, str]
    signing: Literal["none-local", "fake-gcs", "gcs-v4"] = "none-local"


class ScenarioEnvelope(BaseModel):
    scenario: Scenario
    status: str
    updated_at: datetime


class AgentConfigEnvelope(BaseModel):
    config: AgentConfig
    updated_at: datetime


class ReviewRequest(BaseModel):
    action: Literal["approve", "discard"]
    reviewer: str
    comments: str | None = None


class GenerateScenariosRequest(BaseModel):
    """POST /scenarios/generate body: the §4.3 input contract + pool sizes."""

    contract: dict[str, Any]
    n_single: int = Field(default=3, ge=0, le=50)
    n_multi: int = Field(default=0, ge=0, le=50)
    n_adversarial: int = Field(default=0, ge=0, le=50)


class GenerationKickoffResponse(BaseModel):
    job_id: str
    #: False in local/dev mode (no SCENARIO_GEN_JOB_NAME and no injected
    #: trigger): the row stays "pending" and nothing was executed.
    triggered: bool


class GenerationJobStatus(BaseModel):
    job_id: str
    status: Literal["pending", "running", "done", "failed"]
    counts: dict[str, Any] | None = None  # PoolReport.counts when done
    error: str | None = None  # failure message when failed
    created_at: datetime


class HealthResponse(BaseModel):
    status: str = "ok"
    run: dict[str, Any] | None = None
