"""Task 8.5 — pipeline stage 6: automated consistency checks (no LLM).

Three deterministic checks per scenario:

1. **Entity presence** — every entity value conveyed by the caller in the
   goal exists in the initial DB (string containment over canonical values,
   record ids and keys included). Decision-tree branches may reference output
   entities that do not exist until a tool runs. Skipped for adversarial
   scenarios: those *deliberately* present wrong values.
2. **Ground-truth reachability** — applying the *required* expected tool
   calls (in order) to a copy of the initial DB via the real mock executor
   reproduces the ground-truth canonical hash.
3. **Decision-tree totality** — every node covers its choice point: non-empty
   condition, non-empty action (leaves must have actions), unique node ids.

Scenarios with violations are marked for regeneration by the pipeline
(max attempts, then discard-with-reason).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from eval_mocks import (
    MockTool,
    MockToolExecutor,
    ScenarioDB,
    canonicalize,
    ignore_fields_for,
    toolset_for,
)
from eval_schemas import DecisionNode, Scenario

from .models import CheckReport, CheckViolation


def resolve_runtime_toolset(
    scenario: Scenario | dict[str, Any],
) -> tuple[list[MockTool], frozenset[str]] | None:
    """Runtime toolset + registry ignore-fields for the scenario's domain.

    Trials execute the HAND-WRITTEN runtime mocks resolved through the
    ``eval_mocks`` registry (the exact registry the orchestrator's
    ``toolset_factory``/``ignore_fields_factory`` use), so for any registered
    domain those mocks — never LLM-generated ones — are the ground-truth
    authority: a ground truth reconciled against generated mocks that invent
    different field conventions can NEVER match at runtime (task_completion
    structurally 0). Returns ``None`` for unregistered domains, which keep
    the generated-mock path.
    """
    try:
        return toolset_for(scenario), ignore_fields_for(scenario)
    except LookupError:
        return None


def _iter_canonical_strings(value: Any) -> Iterable[str]:
    """All keys and scalar values of a canonicalized DB, as strings."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _iter_canonical_strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _iter_canonical_strings(v)
    elif value is not None:
        yield str(value)


def _check_entities(scenario: Scenario) -> list[CheckViolation]:
    if scenario.intent_type == "adversarial":
        return []  # adversarial callers present wrong entities by design
    referenced_text = scenario.user_goal
    db_strings = list(_iter_canonical_strings(canonicalize(scenario.initial_db)))
    violations: list[CheckViolation] = []
    for entity in scenario.entities:
        value = entity.value.strip()
        if not value or value not in referenced_text:
            continue  # only values the caller actually conveys must be grounded
        if not any(value in s for s in db_strings):
            violations.append(
                CheckViolation(
                    check="entity_missing",
                    detail=(
                        f"entity {entity.type}={value!r} is referenced in the "
                        "caller goal but does not exist in initial_db"
                    ),
                )
            )
    return violations


def _walk_tree(nodes: list[DecisionNode]) -> Iterable[DecisionNode]:
    for node in nodes:
        yield node
        yield from _walk_tree(node.children)


async def _check_reachability(
    scenario: Scenario,
    toolset: list[MockTool],
    ignore_fields: Iterable[str],
) -> list[CheckViolation]:
    db = ScenarioDB(scenario, ignore_fields=ignore_fields)
    executor = MockToolExecutor(toolset, db, scenario)
    required = sorted(
        (c for c in scenario.expected_tool_calls if c.required),
        key=lambda c: c.order if c.order is not None else 1_000_000,
    )
    violations: list[CheckViolation] = []
    for i, call in enumerate(required):
        result = await executor.execute(f"consistency-{i}", call.name, call.arguments)
        if "error" in result:
            violations.append(
                CheckViolation(
                    check="ground_truth_unreachable",
                    detail=(
                        f"required expected call #{i} {call.name}({call.arguments}) "
                        f"failed: {result['error']}"
                    ),
                )
            )
    if db.canonical_hash() != db.hash_of(scenario.ground_truth_db):
        diffs = db.diff(scenario.ground_truth_db)
        preview = "; ".join(str(d) for d in diffs[:5]) or "hash mismatch"
        violations.append(
            CheckViolation(
                check="ground_truth_unreachable",
                detail=(
                    "replaying the required expected tool calls does not reproduce "
                    f"ground_truth_db: {preview}"
                ),
            )
        )
    return violations


async def reconcile_ground_truth(
    scenario: Scenario,
    toolset: list[MockTool],
    *,
    ignore_fields: Iterable[str] = (),
) -> bool:
    """Replace model-predicted final state with the real mock replay state.

    Joint generation cannot predict every implementation detail of a mock
    module generated in a separate model call. The executable mock is the
    evaluation authority, so a successful replay is the only reliable source
    for ``ground_truth_db``. Return ``False`` without mutating the scenario if
    any required call fails; the normal consistency check will report it.
    """
    db = ScenarioDB(scenario, ignore_fields=ignore_fields)
    executor = MockToolExecutor(toolset, db, scenario)
    required = sorted(
        (c for c in scenario.expected_tool_calls if c.required),
        key=lambda c: c.order if c.order is not None else 1_000_000,
    )
    for i, call in enumerate(required):
        result = await executor.execute(f"ground-truth-{i}", call.name, call.arguments)
        if "error" in result:
            return False
    scenario.ground_truth_db = db.data
    return True


def _check_tree_total(scenario: Scenario) -> list[CheckViolation]:
    violations: list[CheckViolation] = []
    seen_ids: set[str] = set()
    for node in _walk_tree(scenario.decision_tree):
        if node.node_id in seen_ids:
            violations.append(
                CheckViolation(
                    check="decision_tree_not_total",
                    detail=f"duplicate decision node id {node.node_id!r}",
                )
            )
        seen_ids.add(node.node_id)
        if not node.condition.strip():
            violations.append(
                CheckViolation(
                    check="decision_tree_not_total",
                    detail=f"node {node.node_id!r} has no condition (choice point uncovered)",
                )
            )
        if not node.action.strip():
            violations.append(
                CheckViolation(
                    check="decision_tree_not_total",
                    detail=f"node {node.node_id!r} has no action (leaf without an outcome)",
                )
            )
    return violations


async def check_scenario(
    scenario: Scenario,
    toolset: list[MockTool],
    *,
    ignore_fields: Iterable[str] = (),
) -> CheckReport:
    """Run all stage-6 consistency checks; empty violations == pass."""
    violations = [
        *_check_entities(scenario),
        *(await _check_reachability(scenario, toolset, ignore_fields)),
        *_check_tree_total(scenario),
    ]
    return CheckReport(scenario_id=scenario.scenario_id, violations=violations)
