from __future__ import annotations

import pytest
from eval_schemas import (
    AgentTextPredicate,
    DecisionNode,
    EntitySpec,
    Scenario,
    ToolResultPredicate,
)
from trial_worker.simulator.state import SimulatorStateMachine


def scenario() -> Scenario:
    return Scenario(
        scenario_id="state-1",
        domain="delivery",
        intent_type="multi",
        user_goal="Get released from order ZO-4471KD.",
        persona_id="impatient-courier",
        entities=[
            EntitySpec(type="order_id", value="ZO-4471KD", spoken_style="character-by-character")
        ],
        decision_tree=[
            DecisionNode(
                node_id="restaurant_closed",
                condition="agent asks why",
                action="Explain that the restaurant closed fifteen minutes ago.",
                children=[
                    DecisionNode(
                        node_id="helper",
                        condition="release is confirmed",
                        action="Ask for a helper for order ZO-4482MN.",
                    )
                ],
            )
        ],
    )


def test_state_exposes_only_current_action_and_advances_deterministically() -> None:
    machine = SimulatorStateMachine(scenario())

    opening = machine.get_next_caller_action("The line just connected")
    assert opening["action"]["action_id"] == "opening"
    # The global entity catalog may include values deferred to later nodes;
    # the implicit opening exposes only its authored instruction.
    assert opening["action"]["entities"] == ()
    # The response contains no future graph/action text.
    assert "restaurant_closed" not in str(opening)
    assert "ZO-4482MN" not in str(opening)

    machine.commit_current_action("opening")
    current = machine.get_next_caller_action("Agent asked what happened")
    assert current["action"] == {
        "action_id": "restaurant_closed",
        "condition": "agent asks why",
        "instruction": "Explain that the restaurant closed fifteen minutes ago.",
        "entities": (),
        "terminal": False,
    }
    assert "ZO-4482MN" not in str(current)

    machine.commit_current_action("restaurant_closed")
    assert machine.current_action.action_id == "helper"


def test_state_rejects_model_attempt_to_jump_future_node() -> None:
    machine = SimulatorStateMachine(scenario())
    with pytest.raises(ValueError, match="current action is 'opening'"):
        machine.commit_current_action("helper")


def test_retried_commit_is_idempotent() -> None:
    machine = SimulatorStateMachine(scenario())
    machine.commit_current_action("opening")
    machine.commit_current_action("opening")
    assert machine.current_action.action_id == "restaurant_closed"
    assert machine.state.committed_action_ids == ["opening"]


def test_tool_result_predicate_overrides_unsupported_model_claim() -> None:
    sample = scenario().model_copy(deep=True)
    sample.decision_tree[0].required_tool_results = [
        ToolResultPredicate(
            tool_name="verify_rider",
            result_path="verified",
            expected_value=True,
        )
    ]
    machine = SimulatorStateMachine(sample)
    machine.commit_current_action("opening")

    assert machine.authorize_current_condition(True) == (
        False,
        "evaluated_agent_evidence",
    )
    machine.observe_tool_result("verify-1", "verify_rider", {"verified": True, "auth_tier": 1})
    assert machine.authorize_current_condition(False) == (
        False,
        "evaluated_agent_evidence",
    )
    machine.observe_agent_output("Your identity is verified.", True)
    assert machine.authorize_current_condition(False) == (
        True,
        "evaluated_agent_evidence",
    )


def test_failed_or_cancelled_tool_result_cannot_authorize_action() -> None:
    sample = scenario().model_copy(deep=True)
    sample.decision_tree[0].required_tool_results = [ToolResultPredicate(tool_name="verify_rider")]
    machine = SimulatorStateMachine(sample)
    machine.commit_current_action("opening")
    machine.observe_tool_result("bad", "verify_rider", {"error": {"code": "IDENTITY_MISMATCH"}})
    assert machine.authorize_current_condition(True)[0] is False

    machine.observe_tool_result("good", "verify_rider", {"verified": True})
    assert machine.authorize_current_condition(False)[0] is False
    machine.observe_agent_output("Verification succeeded.", True)
    assert machine.authorize_current_condition(False)[0] is True
    machine.cancel_tool_results(["good"])
    assert machine.authorize_current_condition(True)[0] is False


def test_current_action_agent_text_predicates_accumulate_across_turns() -> None:
    sample = scenario().model_copy(deep=True)
    sample.decision_tree[0].required_agent_text = [
        AgentTextPredicate(any_of=["rider id", "राइडर आईडी"]),
        AgentTextPredicate(any_of=["last four", "आखिरी चार"]),
    ]
    machine = SimulatorStateMachine(sample)
    machine.commit_current_action("opening")

    machine.observe_agent_output("Do you want the incentive status?", True)
    assert machine.authorize_current_condition(True) == (
        False,
        "evaluated_agent_evidence",
    )
    machine.observe_agent_output("Please provide your rider ID.", True)
    assert machine.authorize_current_condition(True)[0] is False
    machine.observe_agent_output("Now give the last four mobile digits.", True)
    assert machine.authorize_current_condition(False) == (
        True,
        "evaluated_agent_evidence",
    )


def test_agent_text_evidence_does_not_leak_across_actions() -> None:
    sample = scenario().model_copy(deep=True)
    sample.decision_tree[0].required_agent_text = [
        AgentTextPredicate(any_of=["rider id"]),
    ]
    sample.decision_tree[0].children[0].required_agent_text = [
        AgentTextPredicate(any_of=["rider id"]),
    ]
    machine = SimulatorStateMachine(sample)
    machine.commit_current_action("opening")
    machine.observe_agent_output("Please provide your rider ID.", True)
    assert machine.authorize_current_condition(False)[0] is True

    machine.commit_current_action("restaurant_closed")
    assert machine.current_action.action_id == "helper"
    assert machine.authorize_current_condition(True) == (
        False,
        "evaluated_agent_evidence",
    )


def test_failed_next_action_tool_reopens_previous_caller_action() -> None:
    sample = scenario().model_copy(deep=True)
    sample.decision_tree[0].children[0].required_tool_results = [
        ToolResultPredicate(
            tool_name="verify_rider",
            result_path="verified",
            expected_value=True,
        )
    ]
    machine = SimulatorStateMachine(sample)
    machine.commit_current_action("opening")
    machine.commit_current_action("restaurant_closed")
    assert machine.current_action.action_id == "helper"

    machine.observe_tool_result(
        "verify-bad",
        "verify_rider",
        {"error": {"code": "IDENTITY_MISMATCH"}},
    )
    retried = machine.retry_previous_action_if_requested()

    assert retried is not None
    assert retried.action_id == "restaurant_closed"
    assert machine.state.committed_action_ids == ["opening"]
    machine.commit_current_action("restaurant_closed")
    assert machine.current_action.action_id == "helper"


def test_old_failed_tool_does_not_rewind_after_newer_success() -> None:
    sample = scenario().model_copy(deep=True)
    sample.decision_tree[0].children[0].required_tool_results = [
        ToolResultPredicate(
            tool_name="verify_rider",
            result_path="verified",
            expected_value=True,
        )
    ]
    machine = SimulatorStateMachine(sample)
    machine.commit_current_action("opening")
    machine.commit_current_action("restaurant_closed")
    machine.observe_tool_result("verify-bad", "verify_rider", {"error": {"code": "bad"}})
    machine.observe_tool_result("verify-good", "verify_rider", {"verified": True})

    assert machine.retry_previous_action_if_requested() is None
    assert machine.current_action.action_id == "helper"
