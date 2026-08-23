"""Run artifact (Appendix B ``Run``)."""

import hashlib
import json
from typing import Any

from pydantic import Field, model_validator

from ._base import StrictModel
from .simulator_config import SimulatorConfig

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

# Exact SimulatorConfig surface that existed before the typed condition-
# evidence contract. Keep this projection versioned and explicit: deriving it
# from today's model defaults would make a future additive field silently alter
# the historical digest calculation.
_PRE_EVIDENCE_CONTRACT_FIELDS = (
    "backend",
    "model",
    "support_tier",
    "voice",
    "language_code",
    "interaction_mode",
    "vad_mode",
    "state_driver",
    "affective_dialog",
    "proactive_audio",
    "temperature",
    "seed",
    "simulator_release",
)
_PRE_EVIDENCE_CONTRACT_FEATURE_FLAGS = (
    "live_native_enabled",
    "affective_dialog_enabled",
    "proactive_audio_enabled",
    "transactional_prefetch_enabled",
)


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
    simulator_config: SimulatorConfig = Field(default_factory=SimulatorConfig, frozen=True)
    simulator_config_hash: str | None = Field(default=None, frozen=True)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def snapshot_simulator_hash(self) -> "Run":
        config_payload = self.simulator_config.model_dump(mode="json")
        digest = _canonical_hash(config_payload)
        supplied = self.simulator_config_hash
        if supplied is not None and supplied != digest:
            # Stage 1 added the typed evidence contract to SimulatorConfig.
            # Historical rows hashed the otherwise-identical snapshot before
            # those two fixed legacy fields existed. Accept that exact old
            # hash only for the legacy contract so stored runs remain readable
            # without weakening hashes for any current evidence mode.
            legacy_payload = {
                field: config_payload[field] for field in _PRE_EVIDENCE_CONTRACT_FIELDS
            }
            legacy_payload["feature_flags"] = {
                field: config_payload["feature_flags"][field]
                for field in _PRE_EVIDENCE_CONTRACT_FEATURE_FLAGS
            }
            legacy_digest = _canonical_hash(legacy_payload)
            legacy_contract = (
                self.simulator_config.condition_evidence_mode == "legacy_unclassified"
                and self.simulator_config.evidence_contract_version == "legacy-v1"
            )
            if not legacy_contract or supplied != legacy_digest:
                raise ValueError("simulator_config_hash does not match simulator_config")
            # Normalize the in-memory snapshot to the current digest. Fan-out
            # publishes the expanded config, and the consumer independently
            # recomputes this hash; preserving the old digest would make a
            # readable historical run impossible to republish safely.
            object.__setattr__(self, "simulator_config_hash", digest)
            return self
        object.__setattr__(self, "simulator_config_hash", digest)
        return self


def _canonical_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()
