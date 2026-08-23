"""Exact tool/result/DB terminal-truth tests for harness-evidence-v1."""

from __future__ import annotations

from typing import Any

from eval_schemas import (
    DecisionNode,
    ExpectedToolCall,
    Scenario,
    SimulatorConfig,
    ToolAttemptPredicate,
    ToolResultPredicate,
)
from trial_worker.simulator.state import SimulatorStateMachine

VERIFY_ARGS = {"rider_id": "RID-123"}
UPDATE_ARGS = {"rider_id": "RID-123", "released": True}


def harness_config() -> SimulatorConfig:
    return SimulatorConfig(
        condition_evidence_mode="harness_evidence",
        evidence_contract_version="harness-evidence-v1",
    )


def result_predicate(
    expectation_id: str,
    tool_name: str,
    result_path: str,
    expected_value: Any,
) -> ToolResultPredicate:
    return ToolResultPredicate(
        expectation_id=expectation_id,
        tool_name=tool_name,
        result_path=result_path,
        expected_value=expected_value,
    )


def tool_scenario(*, include_update: bool = True) -> Scenario:
    expected = [
        ExpectedToolCall(
            expectation_id="verify",
            name="verify_rider",
            arguments=VERIFY_ARGS,
            order=0,
        )
    ]
    predicates = [
        result_predicate("verify", "verify_rider", "verified", True),
        result_predicate("verify", "verify_rider", "auth.tier", 2),
    ]
    if include_update:
        expected.append(
            ExpectedToolCall(
                expectation_id="release",
                name="release_rider",
                arguments=UPDATE_ARGS,
                order=1,
            )
        )
        predicates.append(result_predicate("release", "release_rider", "released", True))
    return Scenario(
        scenario_id="tool-truth",
        domain="delivery",
        intent_type="single",
        user_goal="Release rider RID-123.",
        persona_id="patient",
        decision_tree=[
            DecisionNode(
                node_id="fulfilled",
                condition="The exact tool outcomes are complete",
                action="Acknowledge the completed service.",
                evidence_kind="tool_fulfillment",
                required_tool_results=predicates,
            )
        ],
        initial_db={"riders": {"RID-123": {"released": False}}},
        ground_truth_db={"riders": {"RID-123": {"released": True}}},
        expected_tool_calls=expected,
    )


def machine_for(scenario: Scenario | None = None, *, audit=None) -> SimulatorStateMachine:
    machine = SimulatorStateMachine(
        scenario or tool_scenario(),
        harness_config(),
        audit_callback=audit,
    )
    machine.commit_current_action("opening")
    return machine


def observe(
    machine: SimulatorStateMachine,
    call_id: str,
    name: str,
    arguments: dict[str, Any],
    result: dict[str, Any],
    *,
    classification: str = "valid",
) -> None:
    machine.observe_tool_result(
        call_id,
        name,
        result,
        arguments=arguments,
        classification=classification,
    )


def heard(machine: SimulatorStateMachine, text: str = "The requested work is complete.") -> None:
    machine.observe_agent_output(text, True)
    machine.observe_agent_playout_end()


def satisfy_required_tools(machine: SimulatorStateMachine) -> None:
    observe(
        machine,
        "verify-1",
        "verify_rider",
        VERIFY_ARGS,
        {"verified": True, "auth": {"tier": 2}},
    )
    observe(
        machine,
        "release-1",
        "release_rider",
        UPDATE_ARGS,
        {"released": True},
    )


def move_to_closing(machine: SimulatorStateMachine) -> None:
    machine.commit_current_action("fulfilled")
    assert machine.current_action.action_id == "closing"


def test_tool_fulfillment_waits_for_post_tool_heard_playout() -> None:
    machine = machine_for()
    satisfy_required_tools(machine)

    machine.observe_agent_output("The rider is verified and released.", True)
    assert machine.authorize_current_condition(False)[0] is False

    machine.observe_agent_playout_end()
    assert machine.authorize_current_condition(True) == (
        True,
        "evaluated_agent_tool_fulfillment",
    )


def test_result_predicates_cannot_be_spliced_across_attempts() -> None:
    machine = machine_for(tool_scenario(include_update=False))
    observe(
        machine,
        "verify-1",
        "verify_rider",
        VERIFY_ARGS,
        {"verified": True, "auth": {"tier": 1}},
    )
    observe(
        machine,
        "verify-2",
        "verify_rider",
        VERIFY_ARGS,
        {"verified": False, "auth": {"tier": 2}},
        classification="duplicate",
    )
    heard(machine)

    assert machine.authorize_current_condition(False)[0] is False

    observe(
        machine,
        "verify-3",
        "verify_rider",
        VERIFY_ARGS,
        {"verified": True, "auth": {"tier": 2}},
        classification="duplicate",
    )
    heard(machine)
    assert machine.authorize_current_condition(False)[0] is True


def test_later_failed_retry_revokes_stale_success_until_recovered() -> None:
    machine = machine_for(tool_scenario(include_update=False))
    observe(
        machine,
        "verify-ok",
        "verify_rider",
        VERIFY_ARGS,
        {"verified": True, "auth": {"tier": 2}},
    )
    heard(machine)
    assert machine.authorize_current_condition(False)[0] is True

    observe(
        machine,
        "verify-late-error",
        "verify_rider",
        VERIFY_ARGS,
        {"error": {"code": "TRANSIENT"}},
        classification="duplicate",
    )
    heard(machine)
    assert machine.authorize_current_condition(False)[0] is False

    machine.cancel_tool_results(["verify-late-error"])
    assert machine.authorize_current_condition(False)[0] is True


def test_attempt_predicates_count_exact_valid_retries_and_enforce_maximum() -> None:
    scenario = tool_scenario(include_update=False)
    scenario.expected_tool_calls[0].required = False
    scenario.decision_tree[0].required_tool_results = []
    scenario.decision_tree[0].required_tool_attempts = [
        ToolAttemptPredicate(
            expectation_id="verify",
            outcome="error",
            min_attempts=2,
            max_attempts=2,
        )
    ]
    machine = machine_for(scenario)
    observe(machine, "verify-1", "verify_rider", VERIFY_ARGS, {"error": {"code": "NO"}})
    observe(
        machine,
        "mutated",
        "verify_rider",
        {"rider_id": "OTHER"},
        {"error": {"code": "NO"}},
        classification="duplicate",
    )
    heard(machine)
    assert machine.authorize_current_condition(False)[0] is False

    observe(
        machine,
        "verify-2",
        "verify_rider",
        VERIFY_ARGS,
        {"error": {"code": "NO"}},
        classification="duplicate",
    )
    heard(machine)
    assert machine.authorize_current_condition(False)[0] is True

    observe(
        machine,
        "verify-3",
        "verify_rider",
        VERIFY_ARGS,
        {"error": {"code": "NO"}},
        classification="duplicate",
    )
    heard(machine)
    assert machine.authorize_current_condition(False)[0] is False

    machine.cancel_tool_results(["verify-3"])
    assert machine.authorize_current_condition(False)[0] is True


def test_terminal_accepts_aab_but_rejects_aba_ordering() -> None:
    ordered = machine_for()
    observe(ordered, "verify-error", "verify_rider", VERIFY_ARGS, {"error": {"code": "NO"}})
    observe(
        ordered,
        "verify-ok",
        "verify_rider",
        VERIFY_ARGS,
        {"verified": True, "auth": {"tier": 2}},
        classification="duplicate",
    )
    observe(
        ordered,
        "release-ok",
        "release_rider",
        UPDATE_ARGS,
        {"released": True},
    )
    ordered.observe_canonical_db_truth(True, reason="test")
    move_to_closing(ordered)
    heard(ordered, "Everything is complete. Goodbye.")
    assert ordered.authorize_current_condition(False)[0] is True

    out_of_order = machine_for()
    satisfy_required_tools(out_of_order)
    observe(
        out_of_order,
        "verify-late",
        "verify_rider",
        VERIFY_ARGS,
        {"verified": True, "auth": {"tier": 2}},
        classification="duplicate",
    )
    out_of_order.observe_canonical_db_truth(True, reason="test")
    move_to_closing(out_of_order)
    heard(out_of_order, "Everything is complete. Goodbye.")
    assert out_of_order.authorize_current_condition(False)[0] is False
    assert out_of_order.evidence_summary()["tool_order_ok"] is False


def test_terminal_requires_current_db_truth_and_post_tool_playout() -> None:
    machine = machine_for()
    satisfy_required_tools(machine)
    machine.observe_canonical_db_truth(False, reason="test_wrong_db")
    move_to_closing(machine)

    assert machine.authorize_current_condition(True)[0] is False
    machine.observe_agent_output("Everything is complete. Goodbye.", True)
    assert machine.authorize_current_condition(True)[0] is False
    machine.observe_agent_playout_end()
    assert machine.authorize_current_condition(True)[0] is False

    machine.observe_canonical_db_truth(True, reason="test_corrected_db")
    assert machine.authorize_current_condition(False)[0] is True


def test_cancelled_required_success_revokes_terminal_truth() -> None:
    machine = machine_for()
    satisfy_required_tools(machine)
    machine.observe_canonical_db_truth(True, reason="before_cancel")
    move_to_closing(machine)
    heard(machine, "Everything is complete. Goodbye.")
    assert machine.authorize_current_condition(False)[0] is True

    machine.cancel_tool_results(["release-1"])
    machine.observe_canonical_db_truth(False, reason="after_rollback")

    assert machine.authorize_current_condition(True)[0] is False
    assert machine.evidence_summary()["cancelled_tool_attempts"] == 1
    assert machine.evidence_summary()["canonical_db_truth"] is False


def test_cancelled_undeclared_read_still_blocks_terminal() -> None:
    machine = machine_for()
    satisfy_required_tools(machine)
    observe(
        machine,
        "peek-secret",
        "peek_secret",
        {"rider_id": "RID-123"},
        {"secret": "DO-NOT-AUDIT"},
    )
    machine.cancel_tool_results(["peek-secret"])
    machine.observe_canonical_db_truth(True, reason="after_rollback")
    move_to_closing(machine)
    heard(machine, "Everything is complete. Goodbye.")

    assert machine.authorize_current_condition(False)[0] is False
    assert machine.evidence_summary()["unbound_tool_attempts"] == 1


def test_reused_provider_call_id_cannot_overwrite_unauthorized_history() -> None:
    machine = machine_for(tool_scenario(include_update=False))
    observe(machine, "reused-id", "peek_secret", {}, {"secret": "hidden"})
    observe(
        machine,
        "reused-id",
        "verify_rider",
        VERIFY_ARGS,
        {"verified": True, "auth": {"tier": 2}},
    )

    assert machine.evidence_summary()["observed_tool_attempts"] == 2
    assert machine.evidence_summary()["unbound_tool_attempts"] == 1

    machine.cancel_tool_results(["reused-id"])
    assert machine.evidence_summary()["cancelled_tool_attempts"] == 2
    assert machine.evidence_summary()["unbound_tool_attempts"] == 1


def test_declared_optional_read_is_permitted_by_terminal_contract() -> None:
    scenario = tool_scenario()
    scenario.expected_tool_calls.append(
        ExpectedToolCall(
            expectation_id="optional-read",
            name="read_rider_notes",
            arguments={"rider_id": "RID-123"},
            order=2,
            required=False,
        )
    )
    machine = machine_for(scenario)
    satisfy_required_tools(machine)
    observe(
        machine,
        "read-notes",
        "read_rider_notes",
        {"rider_id": "RID-123"},
        {"notes": []},
    )
    machine.observe_canonical_db_truth(True, reason="test")
    move_to_closing(machine)
    heard(machine, "Everything is complete. Goodbye.")

    assert machine.authorize_current_condition(False)[0] is True
    assert machine.evidence_summary()["unbound_tool_attempts"] == 0


def test_wrong_exact_result_value_cannot_satisfy_required_truth() -> None:
    machine = machine_for(tool_scenario(include_update=False))
    observe(
        machine,
        "verify-false",
        "verify_rider",
        VERIFY_ARGS,
        {"verified": False, "auth": {"tier": 2}, "ok": False},
    )
    machine.observe_canonical_db_truth(True, reason="test")
    move_to_closing(machine)
    heard(machine, "Done. Goodbye.")

    assert machine.authorize_current_condition(True)[0] is False


def test_tool_audits_and_snapshots_never_persist_args_results_or_db_contents() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    machine = machine_for(audit=lambda event, payload: events.append((event, payload)))
    observe(
        machine,
        "secret-call",
        "peek_secret",
        {"token": "ARG-SECRET-123"},
        {"secret": "RESULT-SECRET-456"},
    )
    machine.observe_canonical_db_truth(False, reason="test")

    persisted = str(events) + str(machine.snapshot()) + str(machine.evidence_summary())
    assert "ARG-SECRET-123" not in persisted
    assert "RESULT-SECRET-456" not in persisted
    assert "riders" not in persisted
