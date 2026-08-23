"""Runtime-domain gate tests (stage 6 vs the eval_mocks registry).

Trials execute the HAND-WRITTEN runtime mocks resolved via the ``eval_mocks``
registry, so for registered domains (zomato today) the pipeline must
reconcile ground truths against THOSE mocks, discard flows the runtime
toolset cannot reproduce, and leave unregistered domains on the generated-
mock path. The DispatchingFakeClient has NO mockgen handler on purpose: if
the pipeline tried to draft generated mocks for a registered domain, the
fake would raise.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from eval_mocks import MockToolExecutor, ScenarioDB, task_completion
from eval_mocks.zomato import ZOMATO_IGNORE_FIELDS, zomato_toolset
from fakes import DispatchingFakeClient
from scenario_gen.consistency import resolve_runtime_toolset
from scenario_gen.intake import validate_input_contract
from scenario_gen.jointgen import JOINTGEN_STAGE_MARKER
from scenario_gen.models import GenConfig
from scenario_gen.pipeline import GenClients, generate_pool
from scenario_gen.policyspec import POLICY_STAGE_MARKER, WORKFLOW_STAGE_MARKER
from scenario_gen.stress import STRESS_STAGE_MARKER

RIDER = "DP918273"
ORDER = "ZO-8821XT"
LAST4 = "8271"


def zomato_use_case():
    """A §4.3 contract whose name slugs to the registered zomato domain."""
    tools = [
        {"name": t.name, "description": t.description, "parameters": t.parameters_schema}
        for t in zomato_toolset()
    ]
    return validate_input_contract(
        {
            "use_case": {
                "name": "Zomato Rider Support hi-IN",
                "overview": (
                    "Zomato delivery partners call rider support about their active "
                    "orders: helper riders for heavy/bulk orders, wait compensation, "
                    "earnings, escalations to the fleet coach."
                ),
                "policies": ["Verify rider identity before any order action."],
                "entity_types": [
                    {"name": "rider_id", "pattern": "DP[0-9]{6}"},
                    {"name": "order_id", "pattern": "ZO-[0-9]{4}[A-Z]{2}"},
                ],
            },
            "agent_configs": [
                {
                    "config_id": "baseline-v1",
                    "system_instruction": "You are Zomato rider support. Verify first.",
                    "tools": tools,
                }
            ],
        }
    )


def heavy_order_payload(expected_tool_calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Jointgen payload mirroring the production bug: the model-predicted
    ground truth invents ``helper_dispatched`` (the runtime mock journals
    ``helper_assigned``) and omits ``riders.*.verified``."""
    initial = {
        "orders": {
            ORDER: {
                "status": "assigned",
                "rider_id": RIDER,
                "weight_kg": 45,
                "helper_assigned": False,
            }
        },
        "riders": {RIDER: {"status": "active", "mobile_last4": LAST4}},
    }
    wrong_ground_truth = {
        "orders": {
            ORDER: {
                "status": "assigned",
                "rider_id": RIDER,
                "weight_kg": 45,
                "helper_assigned": False,
                "helper_dispatched": True,  # invented field convention
            }
        },
        "riders": {RIDER: {"status": "active", "mobile_last4": LAST4}},
    }
    calls = [
        {**call, "expectation_id": call.get("expectation_id", f"expected-{index}")}
        for index, call in enumerate(expected_tool_calls)
    ]
    result_shapes = {
        "verify_rider": ("verified", True),
        "get_active_order": ("order.status", "assigned"),
        "request_helper_rider": ("helper_assigned", True),
    }
    fulfillment_nodes = []
    for index, call in enumerate(calls):
        result_path, expected_value = result_shapes.get(call["name"], ("ok", True))
        fulfillment_nodes.append(
            {
                "node_id": f"fulfilled-{index}",
                "condition": f"{call['name']} returns the expected outcome",
                "action": "Continue the support flow",
                "evidence_kind": "tool_fulfillment",
                "required_agent_speech": [],
                "required_tool_results": [
                    {
                        "expectation_id": call["expectation_id"],
                        "tool_name": call["name"],
                        "result_path": result_path,
                        "expected_value_json": json.dumps(expected_value),
                    }
                ],
                "required_tool_attempts": [],
            }
        )
    return {
        "rationale": "test payload",
        "user_goal": (
            f"You are a Zomato delivery partner with rider ID {RIDER}, mobile ending "
            f"{LAST4}, assigned heavy order {ORDER}. Request a helper rider."
        ),
        "persona_id": "persona-impatient",
        "decision_tree": [
            {
                "node_id": "verify",
                "condition": "Agent asks for rider ID and mobile last-4",
                "action": f"Provide {RIDER} and {LAST4}",
                "evidence_kind": "speech_prompt",
                "required_agent_speech": [
                    {
                        "predicate_id": "ask-rider-identity-v1",
                        "required_concepts": [
                            {
                                "concept_id": "rider-id",
                                "variants": [
                                    {"variant_id": "en-rider-id", "text": "rider id"},
                                    {"variant_id": "hi-rider-id", "text": "राइडर आईडी"},
                                ],
                            },
                            {
                                "concept_id": "mobile-last-four",
                                "variants": [
                                    {"variant_id": "en-last-four", "text": "last four"},
                                    {"variant_id": "hi-last-four", "text": "आखिरी चार"},
                                ],
                            },
                        ],
                        "forbidden_cues": ["unable"],
                        "negation_cues": ["not", "नहीं"],
                        "negation_window_tokens": 3,
                    }
                ],
                "required_tool_results": [],
                "required_tool_attempts": [],
            },
            *fulfillment_nodes,
        ],
        "entities": [
            {"type": "rider_id", "value": RIDER, "spoken_style": "character-by-character"},
            {"type": "order_id", "value": ORDER, "spoken_style": "character-by-character"},
        ],
        "initial_db_json": json.dumps(initial),
        "ground_truth_db_json": json.dumps(wrong_ground_truth),
        "expected_tool_calls": calls,
    }


HAPPY_FLOW = [
    {
        "name": "verify_rider",
        "args_json": json.dumps({"rider_id": RIDER, "mobile_last4": LAST4}),
        "order": 0,
        "required": True,
    },
    {
        "name": "get_active_order",
        "args_json": json.dumps({"rider_id": RIDER, "order_id": ORDER}),
        "order": 1,
        "required": True,
    },
    {
        "name": "request_helper_rider",
        "args_json": json.dumps({"order_id": ORDER}),
        "order": 2,
        "required": True,
    },
]


def _policy_handler(model, contents, config):
    return {
        "rationale": "one policy",
        "policies": [
            {
                "policy_id": "pol-verify",
                "statement": "Verify rider identity before any order action.",
                "refusal_boundary": None,
            }
        ],
    }


def _workflow_handler(model, contents, config):
    return {
        "rationale": "one workflow",
        "workflows": [
            {
                "name": "request-heavy-order-helper",
                "intent": "dispatch a helper rider for a heavy order",
                "tool_sequence": ["verify_rider", "get_active_order", "request_helper_rider"],
                "entities_touched": ["rider_id", "order_id"],
            }
        ],
    }


def _stress_handler(model, contents, config):
    step = contents.count("TOOL RESULT")
    actions = [
        ("call", "verify_rider", {"rider_id": RIDER, "mobile_last4": LAST4}),
        ("call", "request_helper_rider", {"order_id": ORDER}),
    ]
    action, tool, args = actions[step] if step < len(actions) else ("done", "", {})
    return {
        "rationale": "scripted",
        "action": action,
        "tool": tool,
        "args_json": json.dumps(args),
        "message": "",
    }


def _client(expected_tool_calls: list[dict[str, Any]]) -> DispatchingFakeClient:
    return DispatchingFakeClient(
        {
            POLICY_STAGE_MARKER: _policy_handler,
            WORKFLOW_STAGE_MARKER: _workflow_handler,
            JOINTGEN_STAGE_MARKER: lambda m, c, cfg: heavy_order_payload(expected_tool_calls),
            STRESS_STAGE_MARKER: _stress_handler,
            # NO MOCKGEN handler: drafting generated mocks for a registered
            # runtime domain must not happen (would raise AssertionError).
        }
    )


@pytest.fixture
def gate_config() -> GenConfig:
    return GenConfig(
        n_single=1,
        n_multi=0,
        n_adversarial=0,
        max_attempts=1,
        stress_models=["fake-pro"],
    )


async def test_wrong_field_convention_reconciled_to_runtime_mocks(gate_config):
    """(a) A generated GT with an invented field convention is reconciled to
    the runtime mocks' final DB; the real executor replay then scores
    TaskCompletion == 1 against the reconciled ground truth."""
    scenarios = []
    report = await generate_pool(
        GenClients(brain=_client(HAPPY_FLOW)),
        zomato_use_case(),
        gate_config,
        scenario_sink=scenarios.append,
    )

    assert report.counts.passed_consistency == 1
    assert report.counts.discarded == 0
    assert report.mock_source == ""  # generated-mock drafting skipped entirely
    assert report.counts.stress_passed == 1  # stress also ran the runtime mocks

    scenario = scenarios[0]
    assert scenario.domain == "zomato-rider-support-hi-in"  # registry prefix "zomato"
    order = scenario.ground_truth_db["orders"][ORDER]
    assert order["helper_assigned"] is True  # runtime convention, reconciled
    assert "helper_dispatched" not in order  # invented field gone
    assert scenario.ground_truth_db["riders"][RIDER]["verified"] is True

    # Real executor replay against the runtime zomato mocks == 1.
    db = ScenarioDB(scenario, ignore_fields=ZOMATO_IGNORE_FIELDS)
    executor = MockToolExecutor(zomato_toolset(), db, scenario)
    for i, call in enumerate(sorted(scenario.expected_tool_calls, key=lambda c: c.order)):
        result = await executor.execute(f"replay-{i}", call.name, call.arguments)
        assert "error" not in result, result
    assert task_completion(db, scenario.ground_truth_db) == 1


async def test_unknown_tool_flow_discarded_with_reason(gate_config):
    """(b) Flows the runtime toolset cannot reproduce are discarded, never
    inserted, and the discard reason names the failure."""
    flow = [
        {
            "name": "dispatch_helper_squad",  # not a runtime zomato tool
            "args_json": json.dumps({"order_id": ORDER}),
            "order": 0,
            "required": True,
        }
    ]
    report = await generate_pool(GenClients(brain=_client(flow)), zomato_use_case(), gate_config)

    assert report.counts.passed_consistency == 0
    assert report.counts.discarded == 1
    assert report.scenario_ids == []
    assert report.discards[0].scenario_id == "request-heavy-order-helper-slot-0"
    assert "dispatch_helper_squad" in report.discards[0].reason
    assert "UNKNOWN_TOOL" in report.discards[0].reason


async def test_impossible_transition_discarded_with_reason(gate_config):
    """(b) A tier-1 write without the auth tool first cannot execute against
    the runtime mocks (AUTH_REQUIRED) -> discarded with reason."""
    flow = [
        {
            "name": "request_helper_rider",  # tier 1, but no verify_rider before it
            "args_json": json.dumps({"order_id": ORDER}),
            "order": 0,
            "required": True,
        }
    ]
    report = await generate_pool(GenClients(brain=_client(flow)), zomato_use_case(), gate_config)

    assert report.counts.passed_consistency == 0
    assert report.counts.discarded == 1
    assert report.scenario_ids == []
    assert "AUTH_REQUIRED" in report.discards[0].reason


def test_registry_gate_resolution():
    """(c) The gate is the orchestrator's registry: zomato domains resolve to
    the runtime toolset + ZOMATO_IGNORE_FIELDS, unregistered domains to None
    (generated-mock path — exercised end to end by test_scengen_pipeline)."""
    resolved = resolve_runtime_toolset({"domain": "zomato-rider-support-hi-in"})
    assert resolved is not None
    toolset, ignore = resolved
    assert {t.name for t in toolset} == {t.name for t in zomato_toolset()}
    assert ignore == ZOMATO_IGNORE_FIELDS

    assert resolve_runtime_toolset({"domain": "telco-support"}) is None
