from __future__ import annotations

import json

import pytest
from eval_schemas import (
    AgentSpeechPredicate,
    AgentTextPredicate,
    DecisionNode,
    EntitySpec,
    Scenario,
    SimulatorConfig,
    SpeechConceptGroup,
    SpeechConceptVariant,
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


def harness_speech_scenario() -> Scenario:
    return Scenario(
        scenario_id="harness-speech",
        domain="delivery",
        intent_type="single",
        user_goal="Get delivery help for rider DP482913.",
        persona_id="patient-courier",
        entities=[EntitySpec(type="rider_id", value="DP482913")],
        decision_tree=[
            DecisionNode(
                node_id="ask-rider-id",
                condition="Agent asks for the rider identifier",
                action="Reveal rider ID DP482913.",
                evidence_kind="speech_prompt",
                required_agent_speech=[
                    AgentSpeechPredicate(
                        predicate_id="ask-rider-id-v1",
                        required_concepts=[
                            SpeechConceptGroup(
                                concept_id="rider",
                                variants=[
                                    SpeechConceptVariant(variant_id="en-rider", text="rider"),
                                    SpeechConceptVariant(variant_id="hi-rider", text="राइडर"),
                                ],
                            ),
                            SpeechConceptGroup(
                                concept_id="identifier",
                                variants=[
                                    SpeechConceptVariant(variant_id="en-id", text="id"),
                                    SpeechConceptVariant(variant_id="hi-id", text="आईडी"),
                                ],
                            ),
                        ],
                        forbidden_cues=["unable"],
                        negation_cues=["not", "cannot", "नहीं"],
                    )
                ],
            )
        ],
    )


def harness_machine(*, audit=None) -> SimulatorStateMachine:
    machine = SimulatorStateMachine(
        harness_speech_scenario(),
        SimulatorConfig(
            condition_evidence_mode="harness_evidence",
            evidence_contract_version="harness-evidence-v1",
        ),
        audit_callback=audit,
    )
    machine.commit_current_action("opening")
    return machine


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


def test_harness_finished_transcript_waits_for_uninterrupted_playout() -> None:
    machine = harness_machine()

    machine.observe_agent_output("Please share your rider ID.", True)

    assert machine.authorize_current_condition(True) == (
        False,
        "evaluated_agent_speech_prompt",
    )
    assert machine.evidence_summary()["committed_agent_turns"] == 0

    machine.observe_agent_playout_end()

    assert machine.authorize_current_condition(False) == (
        True,
        "evaluated_agent_speech_prompt",
    )
    assert machine.evidence_summary()["committed_agent_turns"] == 1


def test_interrupted_transcript_is_discarded_without_leak_and_reprompt_can_pass() -> None:
    machine = harness_machine()
    machine.observe_agent_output("Please share your rider ID.", True)

    machine.discard_agent_playout("barge_in")

    assert machine.authorize_current_condition(True)[0] is False
    assert machine.evidence_summary()["discarded_agent_turns"] == 1

    machine.observe_agent_output("Kripya apna rider ID share kijiye.", True)
    machine.observe_agent_playout_end()
    assert machine.authorize_current_condition(False)[0] is True


def test_late_finished_fragment_after_interruption_cannot_leak_forward() -> None:
    machine = harness_machine()
    machine.observe_agent_output("Please share your ", False)

    machine.discard_agent_playout("barge_in")
    machine.observe_agent_output("rider ID.", True)

    assert machine.authorize_current_condition(True)[0] is False
    assert machine.evidence_summary()["committed_agent_turns"] == 0

    machine.observe_agent_output("Please share your rider ID.", True)
    machine.observe_agent_playout_end()
    assert machine.authorize_current_condition(False)[0] is True


def test_one_predicate_cannot_be_synthesized_across_separate_turns() -> None:
    machine = harness_machine()
    machine.observe_agent_output("Please tell me which rider you are.", True)
    machine.observe_agent_playout_end()
    machine.observe_agent_output("Now share the ID.", True)
    machine.observe_agent_playout_end()

    assert machine.authorize_current_condition(True)[0] is False

    machine.observe_agent_output("Kripya apna rider ID bataiye.", True)
    machine.observe_agent_playout_end()
    assert machine.authorize_current_condition(False)[0] is True


def test_distinct_predicates_may_match_distinct_completed_turns() -> None:
    sample = harness_speech_scenario().model_copy(deep=True)
    sample.decision_tree[0].required_agent_speech = [
        AgentSpeechPredicate(
            predicate_id="ask-rider-v1",
            required_concepts=[
                SpeechConceptGroup(
                    concept_id="rider",
                    variants=[SpeechConceptVariant(variant_id="en-rider", text="rider")],
                )
            ],
            forbidden_cues=["unable"],
            negation_cues=["not"],
        ),
        AgentSpeechPredicate(
            predicate_id="ask-identifier-v1",
            required_concepts=[
                SpeechConceptGroup(
                    concept_id="identifier",
                    variants=[SpeechConceptVariant(variant_id="en-id", text="id")],
                )
            ],
            forbidden_cues=["unable"],
            negation_cues=["not"],
        ),
    ]
    machine = SimulatorStateMachine(
        sample,
        SimulatorConfig(
            condition_evidence_mode="harness_evidence",
            evidence_contract_version="harness-evidence-v1",
        ),
    )
    machine.commit_current_action("opening")

    machine.observe_agent_output("Which rider is calling?", True)
    machine.observe_agent_playout_end()
    machine.observe_agent_output("Please share the ID.", True)
    machine.observe_agent_playout_end()

    assert machine.authorize_current_condition(False)[0] is True


def test_fifo_pairing_commits_one_finished_transcript_per_playout_end() -> None:
    machine = harness_machine()
    machine.observe_agent_output("Please identify the rider.", True)
    machine.observe_agent_output("Please share the rider ID.", True)

    machine.observe_agent_playout_end()
    assert machine.authorize_current_condition(False)[0] is False
    assert machine.evidence_summary()["pending_agent_turns"] == 1

    machine.observe_agent_playout_end()
    assert machine.authorize_current_condition(False)[0] is True
    assert machine.evidence_summary()["pending_agent_turns"] == 0


def test_stray_playout_end_audits_pairing_anomaly_without_authorizing() -> None:
    events: list[tuple[str, dict]] = []
    machine = harness_machine(audit=lambda event, payload: events.append((event, payload)))

    machine.observe_agent_playout_end()

    assert machine.authorize_current_condition(True)[0] is False
    assert machine.evidence_summary()["pairing_anomalies"] == 1
    assert any(
        event == "agent_evidence_pairing_anomaly" and payload["reason"] == "unpaired_playout_end"
        for event, payload in events
    )


def test_candidate_summary_separates_decision_checks_from_actual_reprompts() -> None:
    machine = harness_machine()

    assert machine.authorize_current_condition(False)[0] is False
    assert machine.authorize_current_condition(False)[0] is False  # dry repeated check
    machine.record_condition_retry("evaluated_agent_speech_prompt")
    machine.observe_agent_output("Please share your rider ID.", True)
    machine.observe_agent_playout_end()
    assert machine.authorize_current_condition(False)[0] is True

    row = next(
        item for item in machine.evidence_summary()["nodes"] if item["node_id"] == "ask-rider-id"
    )
    assert row["decision_checks"] == 3
    assert row["denied_checks"] == 2
    assert row["authorized_checks"] == 1
    assert row["reprompt_count"] == 1
    assert row["reprompt_sources"] == {"evaluated_agent_speech_prompt": 1}
    assert row["matched_variant_counts"] == {"en-id": 1, "en-rider": 1}


def test_candidate_invalid_summary_contains_only_structural_identity() -> None:
    machine = harness_machine()
    machine.mark_candidate_invalid("condition_evidence_exhausted")

    summary = machine.evidence_summary()
    assert summary["candidate_invalid_reason"] == "condition_evidence_exhausted"
    assert summary["candidate_invalid_action_id"] == "ask-rider-id"
    persisted = json.dumps(summary, ensure_ascii=False)
    assert "DP482913" not in persisted
    assert "Please share" not in persisted


def test_boundary_ambiguity_clears_pending_text_and_ask_does_not_commit_reveal() -> None:
    events: list[tuple[str, dict]] = []
    machine = harness_machine(audit=lambda event, payload: events.append((event, payload)))
    machine.observe_agent_output("Please share your rider ID.", True)
    machine.observe_agent_playout_end()
    assert machine.authorize_current_condition(False)[0] is True

    # Authorization only releases the caller instruction; state is unchanged.
    assert machine.current_action.action_id == "ask-rider-id"
    assert machine.state.committed_action_ids == ["opening"]

    # A second unpaired transcript cannot leak beyond the caller commit.
    machine.observe_agent_output("rider id", True)
    machine.commit_current_action("ask-rider-id")
    assert machine.current_action.action_id == "closing"
    assert machine.evidence_summary()["pending_agent_turns"] == 0
    assert machine.evidence_summary()["pairing_anomalies"] == 1
    assert any(event == "agent_evidence_boundary_ambiguity" for event, _ in events)


def test_harness_negation_and_generic_acknowledgment_do_not_authorize() -> None:
    machine = harness_machine()
    machine.observe_agent_output("I cannot request your rider ID.", True)
    machine.observe_agent_playout_end()
    machine.observe_agent_output("हाँ, okay.", True)
    machine.observe_agent_playout_end()

    assert machine.authorize_current_condition(True)[0] is False


def test_decision_audit_redacts_entities_unicode_digits_before_capping() -> None:
    events: list[tuple[str, dict]] = []
    machine = harness_machine(audit=lambda event, payload: events.append((event, payload)))
    machine.observe_agent_output(
        "Please share rider ID DP482913, alternate DP४८२९१३, and digits १२३४. " + "x" * 400,
        True,
    )
    machine.observe_agent_playout_end()

    assert machine.authorize_current_condition(False)[0] is True
    decision = next(
        payload for event, payload in reversed(events) if event == "condition_evidence_decision"
    )
    excerpt = decision["excerpt"]
    assert "DP482913" not in excerpt
    assert "DP४८२९१३" not in excerpt
    assert "१२३४" not in excerpt
    assert "[entity:rider_id]" in excerpt
    assert "[identifier]" in excerpt
    assert "[digits]" in excerpt
    assert len(excerpt) <= 240


def test_legacy_replay_keeps_immediate_transcription_semantics() -> None:
    sample = scenario().model_copy(deep=True)
    sample.decision_tree[0].required_agent_text = [AgentTextPredicate(any_of=["rider id"])]
    machine = SimulatorStateMachine(sample)
    machine.commit_current_action("opening")

    machine.observe_agent_output("Please provide your rider ID.", True)

    assert machine.authorize_current_condition(False)[0] is True
    assert machine.evidence_summary()["committed_agent_turns"] == 1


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


def test_affective_state_defaults_and_clamping() -> None:
    from trial_worker.simulator.state import AffectiveState

    state = AffectiveState()
    assert state.frustration == 0.0
    assert state.confusion == 0.0
    assert state.hurriedness == 0.0
    assert state.relief == 0.0
    assert state.primary_mood == "neutral"

    state.adjust(frustration=1.5, confusion=-0.5, hurriedness=0.8, relief=0.2)
    assert state.frustration == 1.0
    assert state.confusion == 0.0
    assert state.hurriedness == 0.8
    assert state.relief == 0.2
    assert state.primary_mood == "frustrated"


def test_affective_state_primary_mood_determination() -> None:
    from trial_worker.simulator.state import AffectiveState

    assert AffectiveState().primary_mood == "neutral"
    assert AffectiveState(frustration=0.6).primary_mood == "frustrated"
    assert AffectiveState(confusion=0.7).primary_mood == "confused"
    assert AffectiveState(hurriedness=0.8).primary_mood == "hurried"
    assert AffectiveState(relief=0.9).primary_mood == "relieved"


def test_state_machine_affective_state_triggers() -> None:
    machine = SimulatorStateMachine(scenario())
    assert machine.primary_mood == "neutral"

    # Condition retry increases frustration and confusion
    machine.record_condition_retry("test_retry")
    assert machine.affective_state.frustration > 0.0
    assert machine.affective_state.confusion > 0.0

    # Repeated entity request
    machine.record_repeated_entity_request("order_id")
    assert machine.affective_state.frustration >= 0.35

    # Elapsed duration
    machine.record_elapsed_call_duration(120.0)
    assert machine.affective_state.hurriedness > 0.0

    # Milestone commit increases relief and reduces frustration
    prev_frust = machine.affective_state.frustration
    machine.commit_current_action("opening")
    assert machine.affective_state.relief > 0.0
    assert machine.affective_state.frustration < prev_frust

