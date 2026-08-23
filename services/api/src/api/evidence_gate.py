"""Thin API boundary over the shared condition-evidence contract."""

from __future__ import annotations

from typing import Any

from eval_evidence import (
    EQUIVALENCE_TABLE_VERSION,
    EVIDENCE_CONTRACT_VERSION,
    MATCHER_VERSION,
    EvidenceValidationReport,
    is_typed_evidence_candidate,
    validate_scenario_evidence,
)
from eval_schemas import Run, Scenario, SimulatorConfig

__all__ = [
    "approval_validation_report",
    "is_typed_evidence_candidate",
    "snapshot_evidence_instrument",
    "validation_detail",
    "validate_run_scenarios",
]

_APPROVAL_CONFIG = SimulatorConfig(
    condition_evidence_mode="harness_evidence",
    evidence_contract_version=EVIDENCE_CONTRACT_VERSION,
)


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

    mode = run.simulator_config.condition_evidence_mode
    run.metadata["condition_evidence_instrument"] = {
        "mode": mode,
        "contract_version": run.simulator_config.evidence_contract_version,
        "matcher_applied": mode == "harness_evidence",
        "matcher_version": MATCHER_VERSION,
        "equivalence_table_version": EQUIVALENCE_TABLE_VERSION,
    }
