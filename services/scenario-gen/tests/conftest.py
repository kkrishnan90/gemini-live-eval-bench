"""Shared fixtures: a small 'telco' use case + hand-written mock source."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from eval_schemas import Scenario

sys.path.insert(0, str(Path(__file__).parent))  # for `fakes`

#: Hand-written mock module (the unit-test stand-in for LLM-drafted source).
TELCO_MOCK_SOURCE = """\
def _err(code, message):
    return {"error": {"code": code, "message": message}}


def _lookup_account(db, args):
    account = db.get("accounts", args["account_id"])
    if account is None:
        return _err("NOT_FOUND", "no such account")
    return {"account": account}


def _update_plan(db, args):
    account_id = args["account_id"]
    if db.get("accounts", account_id) is None:
        return _err("NOT_FOUND", "no such account")
    if args["plan"] not in ("basic", "premium"):
        return _err("BAD_PLAN", "unknown plan")
    db.set_field("accounts", account_id, "plan", args["plan"])
    return {"updated": True}


def build_toolset():
    return [
        MockTool(
            name="lookup_account",
            description="Look up an account by id.",
            parameters_schema={
                "type": "object",
                "properties": {"account_id": {"type": "string"}},
                "required": ["account_id"],
            },
            fn=_lookup_account,
            writes=False,
        ),
        MockTool(
            name="update_plan",
            description="Change the plan on an account.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "account_id": {"type": "string"},
                    "plan": {"type": "string"},
                },
                "required": ["account_id", "plan"],
            },
            fn=_update_plan,
            writes=True,
        ),
    ]
"""


def telco_contract() -> dict[str, Any]:
    return {
        "use_case": {
            "name": "Telco support",
            "overview": (
                "Callers manage their mobile accounts: look up account details and "
                "upgrade or downgrade their plan. Plans: basic, premium."
            ),
            "resolution_definition": "The requested plan change is applied and confirmed.",
            "policies": ["Never change a plan without explicit caller confirmation."],
            "entity_types": [
                {
                    "name": "account_id",
                    "pattern": "AC[0-9]{3}",
                    "spoken_style": "character-by-character",
                }
            ],
        },
        "agent_configs": [
            {
                "config_id": "baseline-v1",
                "system_instruction": "You are a telco support agent. Confirm before writes.",
                "tools": [
                    {
                        "name": "lookup_account",
                        "description": "Look up an account by id.",
                        "parameters": {
                            "type": "object",
                            "properties": {"account_id": {"type": "string"}},
                            "required": ["account_id"],
                        },
                    },
                    {
                        "name": "update_plan",
                        "description": "Change the plan on an account.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "account_id": {"type": "string"},
                                "plan": {"type": "string"},
                            },
                            "required": ["account_id", "plan"],
                        },
                    },
                ],
            }
        ],
    }


def single_payload(
    account_id: str, name: str = "Ana Sousa", goal_entity: str | None = None
) -> dict[str, Any]:
    """A jointgen structured-output payload (upgrade ``account_id`` to premium).

    ``goal_entity`` overrides the account id referenced in the goal/entities
    (set it to a nonexistent id to make the scenario fail the entity check).
    """
    referenced = goal_entity or account_id
    initial = {"accounts": {account_id: {"name": name, "plan": "basic"}}}
    ground_truth = {"accounts": {account_id: {"name": name, "plan": "premium"}}}
    return {
        "rationale": "test payload",
        "user_goal": f"You are {name}, account {referenced}. Upgrade your plan to premium.",
        "persona_id": "persona-standard",
        "decision_tree": [
            {
                "node_id": "confirm-upgrade",
                "condition": "Agent asks to confirm the premium upgrade",
                "action": "Confirm the upgrade",
                "evidence_kind": "speech_prompt",
                "required_agent_speech": [
                    {
                        "predicate_id": "ask-confirm-premium-v1",
                        "required_concepts": [
                            {
                                "concept_id": "confirm",
                                "variants": [
                                    {"variant_id": "en-confirm", "text": "confirm"},
                                    {"variant_id": "hi-confirm", "text": "पुष्टि"},
                                ],
                            },
                            {
                                "concept_id": "premium",
                                "variants": [
                                    {"variant_id": "en-premium", "text": "premium"},
                                    {"variant_id": "hi-premium", "text": "प्रीमियम"},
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
            {
                "node_id": "upgrade-complete",
                "condition": "The premium upgrade succeeds",
                "action": "Acknowledge completion",
                "evidence_kind": "tool_fulfillment",
                "required_agent_speech": [],
                "required_tool_results": [
                    {
                        "expectation_id": "update-plan-1",
                        "tool_name": "update_plan",
                        "result_path": "updated",
                        "expected_value_json": "true",
                    }
                ],
                "required_tool_attempts": [],
            },
        ],
        "entities": [
            {
                "type": "account_id",
                "value": referenced,
                "spoken_style": "character-by-character",
            }
        ],
        "initial_db_json": json.dumps(initial),
        "ground_truth_db_json": json.dumps(ground_truth),
        "expected_tool_calls": [
            {
                "expectation_id": "update-plan-1",
                "name": "update_plan",
                "args_json": json.dumps({"account_id": account_id, "plan": "premium"}),
                "order": 0,
                "required": True,
            }
        ],
    }


def make_single_scenario(account_id: str, name: str = "Ana Sousa") -> Scenario:
    """A hand-built consistent telco single-intent scenario."""
    from scenario_gen.intake import validate_input_contract
    from scenario_gen.jointgen import coerce_scenario
    from scenario_gen.models import Workflow

    use_case = validate_input_contract(telco_contract())
    workflow = Workflow(
        name=f"upgrade-{account_id.lower()}",
        intent="upgrade plan",
        tool_sequence=["lookup_account", "update_plan"],
        entities_touched=["account_id"],
    )
    return coerce_scenario(
        single_payload(account_id, name=name), use_case=use_case, workflow=workflow, seed=0
    )


@pytest.fixture
def telco_raw() -> dict[str, Any]:
    return telco_contract()


@pytest.fixture
def telco_use_case(telco_raw):
    from scenario_gen.intake import validate_input_contract

    return validate_input_contract(telco_raw)


@pytest.fixture
def telco_toolset():
    from scenario_gen.mockgen import compile_mocks

    return compile_mocks(TELCO_MOCK_SOURCE)
