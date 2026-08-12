"""Trial artifact (Appendix B ``Trial``, lifecycle per §5.2)."""

from enum import StrEnum
from typing import Any

from pydantic import Field

from ._base import StrictModel


class TrialState(StrEnum):
    """Persisted trial lifecycle states (Appendix B)."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    VALIDATING = "validating"
    SCORED = "scored"
    FAILED_INFRA = "failed_infra"


class TrialArtifacts(StrictModel):
    """GCS paths (or local paths) to the per-trial artifact set."""

    user_wav: str
    agent_wav: str
    conversation_wav: str | None = None
    audit_log: str
    bus_events: str
    final_db: str


class TrialUsage(StrictModel):
    """Token/cost accounting from ``usage_metadata``."""

    input_tokens: int = 0
    output_tokens: int = 0
    per_modality: dict[str, int] = Field(default_factory=dict)  # e.g. {"AUDIO": 12000}
    cost_usd: float = 0.0


class BehavioralFidelity(StrictModel):
    """Gate 2 judge output: corruption flags + rationale."""

    flags: dict[str, bool] = Field(default_factory=dict)
    rationale: str | None = None


class TrialValidation(StrictModel):
    """Validation-gate results (§8): filled once state reaches ``validating``."""

    valid_end: bool
    behavioral_fidelity: BehavioralFidelity | None = None
    speech_fidelity_user: float | None = None  # min turn rating, normalized [0,1]


class TrialScores(StrictModel):
    """Metric scores (§9): filled once state reaches ``scored``."""

    task_completion: float | None = None
    faithfulness: float | None = None
    speech_fidelity: float | None = None
    turn_taking: float | None = None
    progression: float | None = None
    conciseness: float | None = None
    diagnostics: dict[str, float] = Field(default_factory=dict)
    rationales: dict[str, str] = Field(default_factory=dict)


class TrialPasses(StrictModel):
    """Thresholded pass/fail per aggregate metric family."""

    eva_a: bool
    eva_x: bool


class Trial(StrictModel):
    """One bot-to-bot audio trial (Appendix B ``Trial``).

    ``validation``, ``scores`` and ``passes`` are optional: they are populated
    as the trial progresses through the §5.2 lifecycle.
    """

    trial_id: str
    run_id: str
    scenario_id: str
    agent_config_id: str
    perturbation_id: str | None = None  # None == clean condition
    trial_index: int = 0
    state: TrialState = TrialState.QUEUED
    rerun_count: int = 0
    resumed: bool = False
    model_versions: dict[str, Any] = Field(default_factory=dict)
    artifacts: TrialArtifacts | None = None
    usage: TrialUsage | None = None
    validation: TrialValidation | None = None
    scores: TrialScores | None = None
    passes: TrialPasses | None = None
