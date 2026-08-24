"""Task 8.3 tests: joint generation parse + coercion into eval_schemas.Scenario."""

from __future__ import annotations

import json

from conftest import single_payload
from fakes import FakeGenAIClient
from scenario_gen.jointgen import entity_count_for_stress, generate_scenario
from scenario_gen.models import Workflow

WORKFLOW = Workflow(
    name="upgrade-plan",
    intent="upgrade the caller's plan",
    tool_sequence=["lookup_account", "update_plan"],
    entities_touched=["account_id"],
)


async def test_generate_scenario_coerces_full_object(telco_use_case):
    client = FakeGenAIClient()
    client.queue_json(single_payload("AC123"))
    scenario = await generate_scenario(client, telco_use_case, WORKFLOW, entity_stress=0.5, seed=7)
    assert scenario.intent_type == "single"
    assert scenario.scenario_id == "telco-support-upgrade-plan-007"
    assert scenario.domain == "telco-support"
    assert scenario.initial_db["accounts"]["AC123"]["plan"] == "basic"
    assert scenario.ground_truth_db["accounts"]["AC123"]["plan"] == "premium"
    assert scenario.expected_tool_calls[0].name == "update_plan"
    assert scenario.expected_tool_calls[0].arguments == {
        "account_id": "AC123",
        "plan": "premium",
    }
    assert scenario.entities[0].value == "AC123"
    assert scenario.decision_tree[0].evidence_kind == "speech_prompt"
    assert scenario.decision_tree[0].required_agent_speech[0].predicate_id
    assert scenario.decision_tree[1].evidence_kind == "tool_fulfillment"
    assert scenario.decision_tree[1].required_tool_results[0].expectation_id == "update-plan-1"
    assert scenario.expected_tool_calls[0].expectation_id == "update-plan-1"
    assert scenario.review.status == "pending"


async def test_unknown_persona_coerced_to_standard(telco_use_case):
    payload = single_payload("AC123")
    payload["persona_id"] = "persona-does-not-exist"
    client = FakeGenAIClient()
    client.queue_json(payload)
    scenario = await generate_scenario(client, telco_use_case, WORKFLOW, entity_stress=0.0, seed=1)
    assert scenario.persona_id == "persona-standard"


async def test_entity_stress_dial_reaches_prompt(telco_use_case):
    client = FakeGenAIClient()
    client.queue_json(single_payload("AC123"))
    await generate_scenario(client, telco_use_case, WORKFLOW, entity_stress=1.0, seed=2)
    system = client.calls[0].config.system_instruction
    n = entity_count_for_stress(1.0)
    assert f"at least {n} distinct alphanumeric" in system
    assert entity_count_for_stress(0.0) < n  # dial is monotonic


async def test_seed_passed_to_generation_config(telco_use_case):
    client = FakeGenAIClient()
    client.queue_json(single_payload("AC123"))
    await generate_scenario(client, telco_use_case, WORKFLOW, entity_stress=0.5, seed=42)
    assert client.calls[0].config.seed == 42
    assert "Variation seed: 42" in str(client.calls[0].contents)


async def test_validation_feedback_reaches_next_generation_prompt(telco_use_case):
    client = FakeGenAIClient()
    client.queue_json(single_payload("AC123"))

    await generate_scenario(
        client,
        telco_use_case,
        WORKFLOW,
        entity_stress=0.5,
        seed=43,
        validation_feedback="lookup_account failed: account AC123 missing",
    )

    prompt = str(client.calls[0].contents)
    assert "previous attempt failed deterministic validation" in prompt
    assert "account AC123 missing" in prompt


async def test_system_prompt_requires_polarity_guard(telco_use_case):
    client = FakeGenAIClient()
    client.queue_json(single_payload("AC123"))
    await generate_scenario(client, telco_use_case, WORKFLOW, entity_stress=0.5, seed=44)
    system = client.calls[0].config.system_instruction
    assert "every AgentSpeechPredicate MUST include at least one forbidden_cues" in system
    assert "or at least one negation_cues entry" in system
    assert "never emit a bare predicate" in system


async def test_polarity_guard_feedback_adds_targeted_instruction(telco_use_case):
    client = FakeGenAIClient()
    client.queue_json(single_payload("AC123"))

    await generate_scenario(
        client,
        telco_use_case,
        WORKFLOW,
        entity_stress=0.5,
        seed=45,
        validation_feedback=(
            "missing_polarity_guard at node 'node_welcome': predicate "
            "'welcome_speech' has no polarity/refusal cues"
        ),
    )

    prompt = str(client.calls[0].contents)
    assert "Polarity guard fix (missing_polarity_guard)" in prompt
    assert "welcome_speech" in prompt  # original feedback still forwarded
    assert "forbidden_cues" in prompt
    assert "negation_cues" in prompt


async def test_malformed_db_string_raises(telco_use_case):
    import pytest
    from scenario_gen.llm import GenerationError

    payload = single_payload("AC123")
    payload["initial_db_json"] = json.dumps(["not", "an", "object"])
    client = FakeGenAIClient()
    client.queue_json(payload)
    with pytest.raises(GenerationError):
        await generate_scenario(client, telco_use_case, WORKFLOW, entity_stress=0.5, seed=3)


async def test_malformed_result_value_string_raises(telco_use_case):
    import pytest
    from scenario_gen.llm import GenerationError

    payload = single_payload("AC123")
    payload["decision_tree"][1]["required_tool_results"][0]["expected_value_json"] = "not-json"
    client = FakeGenAIClient()
    client.queue_json(payload)

    with pytest.raises(GenerationError, match="expected_value_json"):
        await generate_scenario(client, telco_use_case, WORKFLOW, entity_stress=0.5, seed=4)


async def test_invalid_typed_evidence_becomes_regenerable_generation_error(telco_use_case):
    import pytest
    from scenario_gen.llm import GenerationError

    payload = single_payload("AC123")
    payload["decision_tree"][0]["required_agent_speech"][0]["negation_window_tokens"] = 99
    client = FakeGenAIClient()
    client.queue_json(payload)

    with pytest.raises(GenerationError, match="typed condition evidence"):
        await generate_scenario(client, telco_use_case, WORKFLOW, entity_stress=0.5, seed=5)
