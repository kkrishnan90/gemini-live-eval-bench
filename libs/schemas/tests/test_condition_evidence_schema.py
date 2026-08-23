"""Backward-compatible schemas for machine-verifiable condition evidence."""

import json
from pathlib import Path

import pytest
from eval_schemas import (
    AgentSpeechPredicate,
    DecisionNode,
    Scenario,
    SimulatorConfig,
    SpeechConceptGroup,
    SpeechConceptVariant,
    ToolAttemptPredicate,
)
from pydantic import ValidationError

FIXTURES = Path(__file__).parent / "fixtures"


def test_historical_scenario_deserializes_as_legacy_unclassified():
    scenario = Scenario.model_validate_json((FIXTURES / "scenario.json").read_text())

    assert scenario.decision_tree[0].evidence_kind == "legacy_unclassified"
    assert scenario.decision_tree[0].required_agent_speech == []
    assert scenario.decision_tree[0].required_tool_attempts == []
    assert scenario.expected_tool_calls[0].expectation_id is None


def test_historical_simulator_config_gets_legacy_evidence_contract():
    config = SimulatorConfig()

    assert config.condition_evidence_mode == "legacy_unclassified"
    assert config.evidence_contract_version == "legacy-v1"


def test_evidence_contract_changes_the_immutable_simulator_snapshot():
    legacy = SimulatorConfig()
    experimental = SimulatorConfig(
        condition_evidence_mode="model_claim_experimental",
        evidence_contract_version="model-claim-v1",
    )

    assert legacy.model_dump(mode="json") != experimental.model_dump(mode="json")


def test_typed_speech_prompt_round_trips_without_legacy_text():
    node = DecisionNode(
        node_id="ask-rider-id",
        condition="Agent asks for the rider identifier",
        action="Reveal the rider identifier",
        evidence_kind="speech_prompt",
        required_agent_speech=[
            AgentSpeechPredicate(
                predicate_id="ask-rider-id-v1",
                required_concepts=[
                    SpeechConceptGroup(
                        concept_id="rider-identifier",
                        variants=[
                            SpeechConceptVariant(
                                variant_id="hi-latn-rider-id",
                                text="rider id",
                            ),
                            SpeechConceptVariant(
                                variant_id="hi-deva-rider-id",
                                text="राइडर आईडी",
                            ),
                        ],
                    )
                ],
                negation_cues=["नहीं", "cannot"],
            )
        ],
    )

    restored = DecisionNode.model_validate_json(node.model_dump_json())
    assert restored == node
    assert restored.required_agent_text == []


def test_result_and_attempt_predicates_bind_to_expectation_identity():
    node = DecisionNode.model_validate(
        {
            "node_id": "verified",
            "condition": "Rider verification succeeded",
            "action": "Confirm the account",
            "evidence_kind": "tool_fulfillment",
            "required_tool_results": [
                {
                    "expectation_id": "verify-rider-1",
                    "tool_name": "verify_rider",
                    "result_path": "verified",
                    "expected_value": True,
                }
            ],
            "required_tool_attempts": [
                {
                    "expectation_id": "verify-rider-1",
                    "outcome": "success",
                    "min_attempts": 1,
                    "max_attempts": 2,
                }
            ],
        }
    )

    assert node.required_tool_results[0].expectation_id == "verify-rider-1"
    assert node.required_tool_attempts[0].outcome == "success"


def test_attempt_range_rejects_inverted_bounds():
    with pytest.raises(ValidationError, match="max_attempts"):
        ToolAttemptPredicate(
            expectation_id="verify-rider-1",
            min_attempts=2,
            max_attempts=1,
        )


def test_typed_fields_are_present_in_json_schema():
    schema = json.dumps(Scenario.model_json_schema(), sort_keys=True)

    assert "required_agent_speech" in schema
    assert "required_tool_attempts" in schema
    assert "expectation_id" in schema
