"""Fail-closed shared evidence-contract validation tests."""

import pytest
from eval_evidence import (
    EVIDENCE_CONTRACT_VERSION,
    evidence_instrument_identity,
    evidence_instrument_series_key,
    validate_scenario_evidence,
)
from eval_schemas import (
    DecisionNode,
    ExpectedToolCall,
    Scenario,
    SimulatorConfig,
    SpeechConceptGroup,
    SpeechConceptVariant,
    ToolAttemptPredicate,
)


def harness_config(**updates) -> SimulatorConfig:
    values = {
        "condition_evidence_mode": "harness_evidence",
        "evidence_contract_version": EVIDENCE_CONTRACT_VERSION,
    }
    values.update(updates)
    return SimulatorConfig(**values)


def speech_scenario() -> Scenario:
    return Scenario.model_validate(
        {
            "scenario_id": "speech-1",
            "domain": "zomato",
            "intent_type": "single",
            "user_goal": "Get help with a delivery",
            "persona_id": "patient",
            "decision_tree": [
                {
                    "node_id": "ask-rider-id",
                    "condition": "Agent asks for the rider identifier",
                    "action": "Reveal rider id RID-123",
                    "evidence_kind": "speech_prompt",
                    "required_agent_speech": [
                        {
                            "predicate_id": "ask-rider-id-v1",
                            "required_concepts": [
                                {
                                    "concept_id": "rider",
                                    "variants": [
                                        {"variant_id": "en-rider", "text": "rider"},
                                        {"variant_id": "hi-rider", "text": "राइडर"},
                                    ],
                                },
                                {
                                    "concept_id": "identifier",
                                    "variants": [
                                        {"variant_id": "en-id", "text": "id"},
                                        {"variant_id": "hi-id", "text": "आईडी"},
                                    ],
                                },
                            ],
                            "negation_cues": ["not", "नहीं"],
                        }
                    ],
                }
            ],
            "entities": [{"type": "rider_id", "value": "RID-123"}],
        }
    )


def violation_codes(scenario: Scenario, config: SimulatorConfig | None = None) -> set[str]:
    report = validate_scenario_evidence(scenario, config or harness_config())
    return {violation.code for violation in report.violations}


def test_valid_multilingual_speech_prompt_passes():
    assert validate_scenario_evidence(speech_scenario(), harness_config()).ok


def test_legacy_and_experimental_series_remain_compatible():
    scenario = speech_scenario().model_copy(
        update={
            "decision_tree": [
                speech_scenario()
                .decision_tree[0]
                .model_copy(
                    update={
                        "evidence_kind": "legacy_unclassified",
                        "required_agent_speech": [],
                    }
                )
            ]
        }
    )

    assert validate_scenario_evidence(scenario, SimulatorConfig()).ok
    assert validate_scenario_evidence(
        scenario,
        SimulatorConfig(
            condition_evidence_mode="model_claim_experimental",
            evidence_contract_version="model-claim-v1",
        ),
    ).ok


def test_live_native_requires_explicit_evidence_mode():
    scenario = Scenario(
        scenario_id="legacy-live",
        domain="zomato",
        intent_type="single",
        user_goal="Get delivery help",
        persona_id="patient",
    )
    config = SimulatorConfig(
        backend="gemini_live_native",
        simulator_release="vertex-live-native-v1",
        feature_flags={"live_native_enabled": True},
    )

    report = validate_scenario_evidence(scenario, config)

    assert {violation.code for violation in report.violations} == {
        "live_native_requires_explicit_evidence_mode"
    }


def test_instrument_identity_is_derived_from_resolved_config():
    assert evidence_instrument_identity(harness_config()) == {
        "mode": "harness_evidence",
        "contract_version": "harness-evidence-v1",
        "matcher_applied": True,
        "matcher_version": "deterministic-speech-v1",
        "equivalence_table_version": "hi-en-core-v1",
    }


def test_instrument_series_key_binds_config_hash_and_matcher_identity():
    config = harness_config()
    first = evidence_instrument_series_key("a" * 64, config)
    assert len(first) == 64
    assert first == evidence_instrument_series_key("a" * 64, config)
    assert first != evidence_instrument_series_key("b" * 64, config)
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        evidence_instrument_series_key("not-a-digest", config)


def test_harness_rejects_legacy_version_and_legacy_node():
    scenario = speech_scenario()
    scenario.decision_tree[0].evidence_kind = "legacy_unclassified"

    codes = violation_codes(
        scenario,
        SimulatorConfig(
            condition_evidence_mode="harness_evidence",
            evidence_contract_version="legacy-v1",
        ),
    )
    assert "evidence_contract_version_mismatch" in codes
    assert "legacy_node_in_harness" in codes


def test_harness_rejects_wholly_legacy_scenario_without_nodes():
    scenario = Scenario(
        scenario_id="legacy-empty",
        domain="zomato",
        intent_type="single",
        user_goal="Get delivery help",
        persona_id="patient",
    )

    assert "legacy_scenario_in_harness" in violation_codes(scenario)


def test_harness_rejects_malformed_version_token():
    codes = violation_codes(
        speech_scenario(),
        harness_config(evidence_contract_version="Harness Evidence latest"),
    )
    assert "invalid_evidence_contract_version" in codes


def test_speech_prompt_rejects_tool_evidence_and_missing_polarity_guard():
    scenario = speech_scenario()
    node = scenario.decision_tree[0]
    node.required_tool_attempts = [
        ToolAttemptPredicate(expectation_id="verify-1", outcome="success")
    ]
    node.required_agent_speech[0].negation_cues = []

    codes = violation_codes(scenario)
    assert "mixed_evidence_kind" in codes
    assert "missing_polarity_guard" in codes


def test_every_declared_negation_cue_is_effective():
    scenario = speech_scenario()
    predicate = scenario.decision_tree[0].required_agent_speech[0]
    predicate.negation_cues.append("!!!")

    assert "negation_guard_ineffective" in violation_codes(scenario)


def test_harness_rejects_legacy_text_and_untyped_nodes():
    scenario = speech_scenario()
    node = scenario.decision_tree[0]
    node.required_agent_text = [{"any_of": ["rider id"]}]  # type: ignore[list-item]
    node.required_agent_speech = []

    codes = violation_codes(scenario)
    assert "legacy_text_predicate_in_harness" in codes
    assert "speech_prompt_without_speech_evidence" in codes

    node.evidence_kind = "tool_fulfillment"
    assert "tool_fulfillment_without_tool_evidence" in violation_codes(scenario)


def test_generic_and_entity_leaking_variants_reject():
    scenario = speech_scenario()
    groups = scenario.decision_tree[0].required_agent_speech[0].required_concepts
    groups[0].variants[0].text = "ok"
    groups[1].variants[0].text = "RID-123"

    codes = violation_codes(scenario)
    assert "generic_speech_variant" in codes
    assert "entity_value_leakage" in codes


def test_duplicate_predicate_concept_and_variant_ids_reject():
    scenario = speech_scenario()
    node = scenario.decision_tree[0]
    duplicate = node.required_agent_speech[0].model_copy(deep=True)
    node.required_agent_speech.append(duplicate)
    groups = node.required_agent_speech[0].required_concepts
    groups[1].concept_id = groups[0].concept_id
    groups[0].variants[1].variant_id = groups[0].variants[0].variant_id

    codes = violation_codes(scenario)
    assert "duplicate_predicate_id" in codes
    assert "duplicate_concept_id" in codes
    assert "duplicate_variant_id" in codes


def test_cross_node_co_satisfaction_rejects():
    scenario = speech_scenario()
    first = scenario.decision_tree[0]
    second = first.model_copy(deep=True)
    second.node_id = "ask-rider-id-again"
    second.required_agent_speech[0].predicate_id = "ask-rider-id-v2"
    scenario.decision_tree.append(second)

    assert "ambiguous_speech_predicates" in violation_codes(scenario)


def test_ambiguity_matrix_checks_nonprimary_variant_combinations():
    scenario = speech_scenario()
    first = scenario.decision_tree[0]
    first.required_agent_speech[0].required_concepts = [
        SpeechConceptGroup(
            concept_id="first-a",
            variants=[
                SpeechConceptVariant(variant_id="a", text="alpha"),
                SpeechConceptVariant(variant_id="x-a", text="shared x"),
            ],
        ),
        SpeechConceptGroup(
            concept_id="first-b",
            variants=[
                SpeechConceptVariant(variant_id="b", text="beta"),
                SpeechConceptVariant(variant_id="y-a", text="shared y"),
            ],
        ),
    ]
    second = first.model_copy(deep=True)
    second.node_id = "second"
    second.required_agent_speech[0].predicate_id = "second-predicate"
    second.required_agent_speech[0].required_concepts = [
        SpeechConceptGroup(
            concept_id="second-c",
            variants=[
                SpeechConceptVariant(variant_id="c", text="charlie"),
                SpeechConceptVariant(variant_id="x-b", text="shared x"),
            ],
        ),
        SpeechConceptGroup(
            concept_id="second-d",
            variants=[
                SpeechConceptVariant(variant_id="d", text="delta"),
                SpeechConceptVariant(variant_id="y-b", text="shared y"),
            ],
        ),
    ]
    scenario.decision_tree.append(second)

    assert "ambiguous_speech_predicates" in violation_codes(scenario)


def test_tool_fulfillment_requires_exact_bound_result_evidence():
    scenario = speech_scenario()
    scenario.expected_tool_calls = [
        ExpectedToolCall(
            expectation_id="verify-rider-1",
            name="verify_rider",
            arguments={"rider_id": "RID-123"},
            order=0,
        )
    ]
    scenario.decision_tree = [
        DecisionNode.model_validate(
            {
                "node_id": "verified",
                "condition": "Rider verification succeeded",
                "action": "Confirm verification",
                "evidence_kind": "tool_fulfillment",
                "required_tool_results": [
                    {
                        "expectation_id": "verify-rider-1",
                        "tool_name": "verify_rider",
                        "result_path": "verified",
                        "expected_value": True,
                    }
                ],
            }
        )
    ]

    assert validate_scenario_evidence(scenario, harness_config()).ok

    scenario.decision_tree[0].required_tool_results[0].result_path = None
    assert "result_predicate_without_path" in violation_codes(scenario)


def test_required_tools_reject_missing_duplicate_and_wrong_bindings():
    scenario = speech_scenario()
    scenario.expected_tool_calls = [
        ExpectedToolCall(name="verify_rider"),
        ExpectedToolCall(name="lookup_rider"),
    ]

    assert "required_tool_without_expectation_id" in violation_codes(scenario)


def test_expected_tools_require_unambiguous_order():
    scenario = speech_scenario()
    scenario.expected_tool_calls = [
        ExpectedToolCall(expectation_id="tool-1", name="lookup", order=0, required=False),
        ExpectedToolCall(expectation_id="tool-2", name="verify", order=0, required=False),
        ExpectedToolCall(expectation_id="tool-3", name="finish", required=False),
    ]

    codes = violation_codes(scenario)
    assert "duplicate_expected_tool_order" in codes
    assert "expected_tool_without_order" in codes


def test_expected_tools_reject_duplicate_canonical_name_argument_shape():
    scenario = speech_scenario()
    scenario.expected_tool_calls = [
        ExpectedToolCall(
            expectation_id="lookup-required",
            name="lookup",
            arguments={"filters": {"active": True}, "ids": [1, 2]},
            order=0,
        ),
        ExpectedToolCall(
            expectation_id="lookup-optional",
            name="lookup",
            arguments={"ids": [1, 2], "filters": {"active": True}},
            order=1,
            required=False,
        ),
    ]

    assert "duplicate_expected_tool_shape" in violation_codes(scenario)


def test_tool_bindings_reject_duplicate_unknown_and_wrong_name():
    scenario = speech_scenario()
    scenario.expected_tool_calls = [
        ExpectedToolCall(expectation_id="tool-1", name="verify_rider"),
        ExpectedToolCall(expectation_id="tool-1", name="lookup_rider", required=False),
    ]
    scenario.decision_tree = [
        DecisionNode.model_validate(
            {
                "node_id": "verified",
                "condition": "Verification succeeds",
                "action": "Continue",
                "evidence_kind": "tool_fulfillment",
                "required_tool_results": [
                    {
                        "expectation_id": "tool-1",
                        "tool_name": "wrong_tool",
                        "result_path": "verified",
                        "expected_value": True,
                    }
                ],
                "required_tool_attempts": [{"expectation_id": "missing-tool", "outcome": "error"}],
            }
        )
    ]

    codes = violation_codes(scenario)
    assert "duplicate_expectation_id" in codes
    assert "result_tool_name_mismatch" in codes
    assert "unknown_attempt_expectation" in codes


def test_duplicate_node_identity_rejects():
    scenario = speech_scenario()
    second = scenario.decision_tree[0].model_copy(deep=True)
    second.required_agent_speech[0].predicate_id = "second-predicate"
    scenario.decision_tree.append(second)

    assert "duplicate_node_id" in violation_codes(scenario)
