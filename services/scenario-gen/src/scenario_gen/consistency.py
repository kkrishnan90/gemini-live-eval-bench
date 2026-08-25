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
4. **Condition evidence** — when requested by the generation pipeline, the
   shared headline contract validates typed nodes and exact expected results
   are replayed through the same registered mocks used by trials.

Scenarios with violations are marked for regeneration by the pipeline
(max attempts, then discard-with-reason).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from eval_evidence import (
    EVIDENCE_CONTRACT_VERSION,
    match_tool_result_predicate,
    validate_scenario_evidence,
)
from eval_mocks import (
    MockTool,
    MockToolExecutor,
    ScenarioDB,
    canonicalize,
    ignore_fields_for,
    toolset_for,
)
from eval_schemas import DecisionNode, Scenario, SimulatorConfig

from .models import CheckReport, CheckViolation

_HARNESS_EVIDENCE_CONFIG = SimulatorConfig(
    condition_evidence_mode="harness_evidence",
    evidence_contract_version=EVIDENCE_CONTRACT_VERSION,
)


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


async def _check_evidence_replay(
    scenario: Scenario,
    toolset: list[MockTool],
    ignore_fields: Iterable[str],
) -> list[CheckViolation]:
    """Replay authored expectations and verify exact result/attempt evidence."""

    nodes = list(_walk_tree(scenario.decision_tree))
    referenced_ids = {
        predicate.expectation_id
        for node in nodes
        for predicate in (*node.required_tool_results, *node.required_tool_attempts)
        if predicate.expectation_id
    }
    calls = sorted(
        (
            call
            for call in scenario.expected_tool_calls
            if call.required or call.expectation_id in referenced_ids
        ),
        key=lambda call: call.order if call.order is not None else 1_000_000,
    )
    db = ScenarioDB(scenario, ignore_fields=ignore_fields)
    executor = MockToolExecutor(toolset, db, scenario)
    results: dict[str, dict[str, Any]] = {}
    classifications: dict[str, str] = {}
    for index, call in enumerate(calls):
        if not call.expectation_id:
            continue
        result = await executor.execute(
            f"evidence-replay-{index}",
            call.name,
            call.arguments,
        )
        results[call.expectation_id] = result
        classifications[call.expectation_id] = executor.call_log[-1].classification

    violations: list[CheckViolation] = []
    for node in nodes:
        for predicate in node.required_tool_results:
            expectation_id = predicate.expectation_id or ""
            result = results.get(expectation_id)
            if result is None:
                violations.append(
                    CheckViolation(
                        check="condition_evidence_invalid",
                        detail=(
                            f"node {node.node_id!r} result predicate references "
                            f"unreplayed expectation {expectation_id!r}"
                        ),
                    )
                )
                continue
            matched = match_tool_result_predicate(result, predicate)
            if not matched.matched:
                keys_hint = (
                    f"; available mock result keys: {list(result.keys())}"
                    if matched.rejection_reason == "result_path_not_found" and isinstance(result, dict)
                    else ""
                )
                violations.append(
                    CheckViolation(
                        check="condition_evidence_invalid",
                        detail=(
                            f"node {node.node_id!r} expectation {expectation_id!r} "
                            f"failed exact result predicate {predicate.result_path!r}: "
                            f"{matched.rejection_reason}{keys_hint}; actual={matched.actual_value!r}"
                        ),
                    )
                )
        for predicate in node.required_tool_attempts:
            expectation_id = predicate.expectation_id
            result = results.get(expectation_id)
            if result is None:
                violations.append(
                    CheckViolation(
                        check="condition_evidence_invalid",
                        detail=(
                            f"node {node.node_id!r} attempt predicate references "
                            f"unreplayed expectation {expectation_id!r}"
                        ),
                    )
                )
                continue
            classification = classifications[expectation_id]
            if classification not in {"valid", "duplicate"}:
                violations.append(
                    CheckViolation(
                        check="condition_evidence_invalid",
                        detail=(
                            f"expectation {expectation_id!r} produced {classification!r}, "
                            "so its error is an authoring/schema failure rather than "
                            "a valid deliberate tool outcome"
                        ),
                    )
                )
                continue
            observed_outcome = "error" if "error" in result else "success"
            if predicate.outcome != "any" and predicate.outcome != observed_outcome:
                violations.append(
                    CheckViolation(
                        check="condition_evidence_invalid",
                        detail=(
                            f"expectation {expectation_id!r} declares outcome "
                            f"{predicate.outcome!r} but replay observed {observed_outcome!r}"
                        ),
                    )
                )
    return violations


async def _check_condition_evidence(
    scenario: Scenario,
    toolset: list[MockTool],
    ignore_fields: Iterable[str],
) -> list[CheckViolation]:
    report = validate_scenario_evidence(scenario, _HARNESS_EVIDENCE_CONFIG)
    if not report.ok:
        return [
            CheckViolation(
                check="condition_evidence_invalid",
                detail=(
                    f"{violation.code}"
                    f"{f' at node {violation.node_id!r}' if violation.node_id else ''}: "
                    f"{violation.detail}"
                ),
            )
            for violation in report.violations
        ]
    return await _check_evidence_replay(scenario, toolset, ignore_fields)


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
    require_harness_evidence: bool = False,
) -> CheckReport:
    """Run all stage-6 consistency checks; empty violations == pass."""
    violations = [
        *_check_entities(scenario),
        *(await _check_reachability(scenario, toolset, ignore_fields)),
        *_check_tree_total(scenario),
    ]
    if require_harness_evidence:
        violations.extend(await _check_condition_evidence(scenario, toolset, ignore_fields))
    return CheckReport(scenario_id=scenario.scenario_id, violations=violations)
