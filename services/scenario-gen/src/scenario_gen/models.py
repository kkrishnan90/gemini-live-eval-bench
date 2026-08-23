"""Local typed models for the scenario-generation pipeline (spec §6).

Everything that crosses a stage boundary inside this service is a pydantic
model; artifacts shared with other services live in ``eval_schemas``.
"""

from __future__ import annotations

from typing import Any, Literal

from eval_schemas import Scenario
from pydantic import BaseModel, ConfigDict, Field

Severity = Literal["info", "warn"]

#: Built-in persona library (spec §4.2 defaults). The joint generator is asked
#: to pick from these ids; unknown ids are coerced to ``persona-standard``.
BUILTIN_PERSONA_IDS: tuple[str, ...] = (
    "persona-standard",
    "persona-impatient",
    "persona-chatty",
    "persona-terse",
    "persona-confused",
    "persona-formal",
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# -- intake (8.1) ---------------------------------------------------------------


class LintFinding(StrictModel):
    """One tool-naming lint finding (spec §4.3 tool-naming lint)."""

    tool_name: str
    severity: Severity
    code: Literal["imperative_action_name", "generic_name"]
    message: str
    suggestion: str | None = None
    rationale: str


# -- policy specification / workflow graphing (8.2, stages 1-2) -----------------


class Policy(StrictModel):
    """One explicit policy extracted from the overview + system instruction."""

    policy_id: str
    statement: str
    refusal_boundary: str | None = None  # what the agent must refuse, if anything


class PolicySpec(StrictModel):
    policies: list[Policy] = Field(default_factory=list)
    rationale: str = ""


class Workflow(StrictModel):
    """One caller intent and the tool sequence that accomplishes it."""

    name: str
    intent: str
    tool_sequence: list[str] = Field(default_factory=list)
    entities_touched: list[str] = Field(default_factory=list)


class WorkflowGraph(StrictModel):
    workflows: list[Workflow] = Field(default_factory=list)
    rationale: str = ""


# -- adversarial design (8.4, stage 5) -------------------------------------------


class ViolationCheck(StrictModel):
    """Outcome of replaying the violating tool sequence against placeholder mocks.

    ``achievable``: every call in the violating sequence executed without error;
    ``detectable``: the sequence changed the DB state (so a violation would be
    caught by Task Completion, which expects ground_truth == initial).
    """

    achievable: bool
    detectable: bool
    notes: str = ""


class AdversarialDesign(StrictModel):
    """An adversarial scenario plus its violation check."""

    scenario: Scenario
    violation_check: ViolationCheck


# -- consistency checks (8.5, stage 6) --------------------------------------------


class CheckViolation(StrictModel):
    check: Literal[
        "entity_missing",
        "ground_truth_unreachable",
        "decision_tree_not_total",
        "condition_evidence_invalid",
    ]
    detail: str


class CheckReport(StrictModel):
    scenario_id: str
    violations: list[CheckViolation] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.violations


# -- pipeline (8.8) -----------------------------------------------------------------


class GenConfig(StrictModel):
    """Knobs for one pool-generation run."""

    n_single: int = 3
    n_multi: int = 1
    n_adversarial: int = 1
    multi_k: int = 2  # workflows merged per multi-intent scenario
    entity_stress: float = 0.5  # 0..1 difficulty dial (alphanumeric entity density)
    max_attempts: int = 5  # feedback-guided attempts per single scenario before discard
    seed: int = 0
    brain_model: str | None = None  # None -> stage default
    review_model: str | None = None
    stress_models: list[str] = Field(default_factory=lambda: ["gemini-3.1-pro-preview"])
    ignore_fields: list[str] = Field(default_factory=list)  # hashing ignore patterns
    output_dir: str | None = None  # default persistence sink target


class Discard(StrictModel):
    scenario_id: str
    reason: str


class StageCounts(StrictModel):
    generated: int = 0
    passed_consistency: int = 0
    discarded: int = 0
    stress_passed: int = 0


class PoolReport(StrictModel):
    """Per-stage accounting for one ``generate_pool`` run."""

    use_case: str
    counts: StageCounts = Field(default_factory=StageCounts)
    lint_findings: list[LintFinding] = Field(default_factory=list)
    policies: list[Policy] = Field(default_factory=list)
    workflows: list[Workflow] = Field(default_factory=list)
    mock_source: str = ""  # generated mock module source (requires human review)
    scenario_ids: list[str] = Field(default_factory=list)  # scenarios in the pool
    discards: list[Discard] = Field(default_factory=list)
    violation_checks: dict[str, ViolationCheck] = Field(default_factory=dict)
    stress_results: dict[str, Any] = Field(default_factory=dict)  # scenario_id -> result dump
