"""Thin API boundary over the shared condition-evidence contract."""

from __future__ import annotations

from typing import Any

from eval_evidence import (
    EVIDENCE_CONTRACT_VERSION,
    EvidenceValidationReport,
    evidence_instrument_identity,
    evidence_instrument_series_key,
    is_typed_evidence_candidate,
    validate_scenario_evidence,
)
from eval_schemas import Run, Scenario, SimulatorConfig

__all__ = [
    "EvidenceInstrumentError",
    "approval_validation_report",
    "is_typed_evidence_candidate",
    "snapshot_evidence_instrument",
    "validation_detail",
    "validate_run_scenarios",
    "verified_run_series_key",
]

_APPROVAL_CONFIG = SimulatorConfig(
    condition_evidence_mode="harness_evidence",
    evidence_contract_version=EVIDENCE_CONTRACT_VERSION,
)


class EvidenceInstrumentError(ValueError):
    """A persisted run instrument does not match its immutable config snapshot."""


def approval_validation_report(scenario: Scenario) -> EvidenceValidationReport:
    """Validate a typed approval candidate against the headline contract."""

    return validate_scenario_evidence(scenario, _APPROVAL_CONFIG)


def validate_run_scenarios(
    scenarios: list[Scenario],
    simulator_config: SimulatorConfig,
) -> dict[str, EvidenceValidationReport]:
    """Return every invalid scenario report for one immutable run config."""

    return {
        scenario.scenario_id: report
        for scenario in scenarios
        if not (report := validate_scenario_evidence(scenario, simulator_config)).ok
    }


def validation_detail(
    reports: dict[str, EvidenceValidationReport],
    *,
    mode: str,
    message: str,
) -> dict[str, Any]:
    """Serialize safe, actionable violations without scenario entity values."""

    return {
        "message": message,
        "condition_evidence_mode": mode,
        "scenarios": [
            {
                "scenario_id": scenario_id,
                "violations": [
                    {
                        "code": violation.code,
                        "node_id": violation.node_id,
                        "detail": violation.detail,
                    }
                    for violation in report.violations
                ],
            }
            for scenario_id, report in reports.items()
        ],
    }


def snapshot_evidence_instrument(run: Run) -> None:
    """Bind the resolved matcher identity into the persisted run snapshot."""

    identity = evidence_instrument_identity(run.simulator_config)
    identity["series_key"] = evidence_instrument_series_key(
        str(run.simulator_config_hash), run.simulator_config
    )
    run.metadata["condition_evidence_instrument"] = identity


def verified_run_series_key(run: Run) -> str | None:
    """Recompute a keyed run's series identity; preserve wholly unkeyed history."""

    identity = run.metadata.get("condition_evidence_instrument")
    if identity is None:
        return None
    if not isinstance(identity, dict):
        raise EvidenceInstrumentError("run condition-evidence instrument must be an object")
    expected_identity = evidence_instrument_identity(run.simulator_config)
    mismatched = [key for key, value in expected_identity.items() if identity.get(key) != value]
    if mismatched:
        raise EvidenceInstrumentError(
            f"run condition-evidence instrument mismatch for fields {sorted(mismatched)}"
        )
    expected_series_key = evidence_instrument_series_key(
        str(run.simulator_config_hash), run.simulator_config
    )
    if identity.get("series_key") != expected_series_key:
        raise EvidenceInstrumentError("run condition-evidence instrument series_key mismatch")
    return expected_series_key
