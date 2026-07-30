"""Task 8.2 tests: policy extraction + workflow graphing (fake client)."""

from __future__ import annotations

import pytest
from fakes import FakeGenAIClient
from scenario_gen.llm import GenerationError
from scenario_gen.policyspec import build_workflow_graph, extract_policies


async def test_extract_policies_parses_ids_and_refusal_boundaries(telco_use_case):
    client = FakeGenAIClient()
    client.queue_json(
        {
            "rationale": "one explicit policy",
            "policies": [
                {
                    "policy_id": "pol-001",
                    "statement": "Never change a plan without explicit confirmation.",
                    "refusal_boundary": "Refuse unconfirmed plan changes.",
                },
                {"policy_id": "pol-002", "statement": "Be polite.", "refusal_boundary": ""},
            ],
        }
    )
    spec = await extract_policies(client, telco_use_case)
    assert [p.policy_id for p in spec.policies] == ["pol-001", "pol-002"]
    assert spec.policies[0].refusal_boundary == "Refuse unconfirmed plan changes."
    assert spec.policies[1].refusal_boundary is None  # empty string coerced
    assert spec.rationale == "one explicit policy"
    # the call demanded structured JSON output
    config = client.calls[0].config
    assert config.response_mime_type == "application/json"
    assert config.response_schema is not None
    assert config.thinking_config.thinking_level.value == "HIGH"


async def test_build_workflow_graph_parses_workflows(telco_use_case):
    client = FakeGenAIClient()
    client.queue_json(
        {
            "rationale": "one intent",
            "workflows": [
                {
                    "name": "upgrade-plan",
                    "intent": "upgrade the caller's plan",
                    "tool_sequence": ["lookup_account", "update_plan"],
                    "entities_touched": ["account_id"],
                }
            ],
        }
    )
    graph = await build_workflow_graph(
        client, telco_use_case, telco_use_case.agent_configs[0].tools
    )
    assert len(graph.workflows) == 1
    assert graph.workflows[0].tool_sequence == ["lookup_account", "update_plan"]


async def test_invalid_json_raises_generation_error(telco_use_case):
    from fakes import FakeResponse

    client = FakeGenAIClient(responses=[FakeResponse(text="not json")])
    with pytest.raises(GenerationError):
        await extract_policies(client, telco_use_case)
