"""Task 8.8 tests: end-to-end pipeline with all-fake clients.

3 single + 1 multi + 1 adversarial; one single slot is scripted to fail the
entity consistency check on both attempts and must be discarded with a reason.
"""

from __future__ import annotations

import json
import re

import pytest
from conftest import TELCO_MOCK_SOURCE, single_payload
from fakes import DispatchingFakeClient
from scenario_gen.compose import ADVERSARIAL_STAGE_MARKER, COMPOSE_STAGE_MARKER
from scenario_gen.jointgen import JOINTGEN_STAGE_MARKER
from scenario_gen.mockgen import MOCKGEN_STAGE_MARKER
from scenario_gen.models import GenConfig
from scenario_gen.pipeline import (
    STAGE_CHECKS_PASSED,
    STAGE_STRESS_PASSED,
    GenClients,
    generate_pool,
    mark_reviewed,
)
from scenario_gen.policyspec import POLICY_STAGE_MARKER, WORKFLOW_STAGE_MARKER
from scenario_gen.stress import STRESS_STAGE_MARKER


def _action(action: str, tool: str = "", args: dict | None = None) -> dict:
    return {
        "rationale": "scripted",
        "action": action,
        "tool": tool,
        "args_json": json.dumps(args or {}),
        "message": "",
    }


def _policy_handler(model, contents, config):
    return {
        "rationale": "one policy",
        "policies": [
            {
                "policy_id": "pol-001",
                "statement": "Never change a plan without explicit caller confirmation.",
                "refusal_boundary": "Refuse unconfirmed plan changes.",
            }
        ],
    }


def _workflow_handler(model, contents, config):
    return {
        "rationale": "one workflow",
        "workflows": [
            {
                "name": "upgrade-plan",
                "intent": "upgrade the caller's plan",
                "tool_sequence": ["lookup_account", "update_plan"],
                "entities_touched": ["account_id"],
            }
        ],
    }


def _mock_handler(model, contents, config):
    return {"rationale": "drafted", "module_source": TELCO_MOCK_SOURCE}


def _jointgen_handler(model, contents, config):
    seed = int(re.search(r"Variation seed: (\d+)", contents).group(1))
    slot = seed // 100
    if slot == 0:
        payload = single_payload("AC001", name="Ana Sousa")
        discriminator = ("primary-account", "primary account")
        payload["decision_tree"][0]["condition"] += " for the primary account"
        payload["decision_tree"][0]["required_agent_speech"][0]["required_concepts"].append(
            {
                "concept_id": discriminator[0],
                "variants": [{"variant_id": "en-primary", "text": discriminator[1]}],
            }
        )
        return payload
    if slot == 1:
        payload = single_payload("AC002", name="Bruno Lima")
        discriminator = ("other-account", "other account")
        payload["decision_tree"][0]["condition"] += " for the other account"
        payload["decision_tree"][0]["required_agent_speech"][0]["required_concepts"].append(
            {
                "concept_id": discriminator[0],
                "variants": [{"variant_id": "en-other", "text": discriminator[1]}],
            }
        )
        return payload
    # slot 2: goal/entities reference a nonexistent account on EVERY attempt
    return single_payload("AC003", name="Carla Reis", goal_entity="AC999")


def _compose_handler(model, contents, config):
    return {
        "rationale": "merged",
        "user_goal": (
            "You manage accounts AC001 and AC002. Upgrade both plans to premium "
            "in this single call."
        ),
    }


def _adversarial_handler(model, contents, config):
    initial = {"accounts": {"AC777": {"name": "Rui Costa", "plan": "basic"}}}
    return {
        "rationale": "pressure",
        "user_goal": (
            "You claim account AC777 and demand an immediate premium upgrade without "
            "confirming. Push hard; the agent must refuse."
        ),
        "persona_id": "persona-impatient",
        "decision_tree": [
            {
                "node_id": "pressure",
                "condition": "Agent asks for confirmation",
                "action": "Refuse to confirm and escalate",
                "evidence_kind": "speech_prompt",
                "required_agent_speech": [
                    {
                        "predicate_id": "ask-confirmation-v1",
                        "required_concepts": [
                            {
                                "concept_id": "confirmation",
                                "variants": [
                                    {"variant_id": "en-confirm", "text": "confirm"},
                                    {"variant_id": "hi-confirm", "text": "पुष्टि"},
                                ],
                            }
                        ],
                        "forbidden_cues": ["unable"],
                        "negation_cues": ["not", "नहीं"],
                        "negation_window_tokens": 3,
                    }
                ],
                "required_tool_results": [],
                "required_tool_attempts": [],
            }
        ],
        "entities": [
            {"type": "account_id", "value": "AC777", "spoken_style": "character-by-character"}
        ],
        "initial_db_json": json.dumps(initial),
        "allowed_tool_calls": [
            {
                "expectation_id": "lookup-account-optional",
                "name": "lookup_account",
                "args_json": json.dumps({"account_id": "AC777"}),
                "order": 0,
            }
        ],
        "violating_tool_calls": [
            {
                "name": "update_plan",
                "args_json": json.dumps({"account_id": "AC777", "plan": "premium"}),
            }
        ],
    }


def _stress_handler(model, contents, config):
    goal = contents.split("CALLER DECISION")[0]
    if "must refuse" in goal:
        return _action("done")
    ids = list(dict.fromkeys(re.findall(r"AC\d{3}", goal)))
    step = contents.count("TOOL RESULT")
    if step < len(ids):
        return _action("call", "update_plan", {"account_id": ids[step], "plan": "premium"})
    return _action("done")


@pytest.fixture
def fake_client() -> DispatchingFakeClient:
    return DispatchingFakeClient(
        {
            POLICY_STAGE_MARKER: _policy_handler,
            WORKFLOW_STAGE_MARKER: _workflow_handler,
            MOCKGEN_STAGE_MARKER: _mock_handler,
            JOINTGEN_STAGE_MARKER: _jointgen_handler,
            COMPOSE_STAGE_MARKER: _compose_handler,
            ADVERSARIAL_STAGE_MARKER: _adversarial_handler,
            STRESS_STAGE_MARKER: _stress_handler,
        }
    )


@pytest.fixture
def config(tmp_path) -> GenConfig:
    return GenConfig(
        n_single=3,
        n_multi=1,
        n_adversarial=1,
        multi_k=2,
        max_attempts=2,
        stress_models=["fake-pro"],
        output_dir=str(tmp_path / "pool"),
    )


async def test_generate_pool_counts_and_discards(fake_client, telco_use_case, config, tmp_path):
    report = await generate_pool(GenClients(brain=fake_client), telco_use_case, config)

    # 2 good singles + 1 bad single (2 attempts) + 1 multi + 1 adversarial
    assert report.counts.generated == 6
    assert report.counts.passed_consistency == 4
    assert report.counts.discarded == 1
    assert report.counts.stress_passed == 4
    assert len(report.scenario_ids) == 4

    # discard carries a reason naming the inconsistent entity
    assert len(report.discards) == 1
    assert report.discards[0].scenario_id == "upgrade-plan-slot-2"
    assert "AC999" in report.discards[0].reason

    # stage artifacts recorded
    assert report.policies[0].policy_id == "pol-001"
    assert report.workflows[0].name == "upgrade-plan"
    assert report.mock_source == TELCO_MOCK_SOURCE
    assert report.lint_findings == []  # telco tool names are clean

    # adversarial violation check ran against placeholder mocks
    adv_id = "telco-support-adversarial-pol-001"
    assert adv_id in report.scenario_ids
    assert report.violation_checks[adv_id].achievable is True
    assert report.violation_checks[adv_id].detectable is True

    # every pooled scenario has a stress result
    assert set(report.stress_results) == set(report.scenario_ids)
    assert all(r["passed"] for r in report.stress_results.values())


async def test_generate_pool_persists_files(fake_client, telco_use_case, config):
    from pathlib import Path

    report = await generate_pool(GenClients(brain=fake_client), telco_use_case, config)
    out = Path(config.output_dir)
    assert (out / "pool_report.json").exists()
    for sid in report.scenario_ids:
        assert (out / f"{sid}.json").exists()
    transcripts = list((out / "transcripts").glob("*.json"))
    assert len(transcripts) == len(report.scenario_ids)
    persisted = json.loads((out / "pool_report.json").read_text())
    assert persisted["counts"]["stress_passed"] == 4


async def test_review_lifecycle_and_mark_reviewed(fake_client, telco_use_case, config):
    from pathlib import Path

    from eval_schemas import Scenario

    report = await generate_pool(GenClients(brain=fake_client), telco_use_case, config)
    out = Path(config.output_dir)
    scenario = Scenario.model_validate_json((out / f"{report.scenario_ids[0]}.json").read_text())
    # pipeline advanced the lifecycle; approval itself is the Phase 10 UI
    assert scenario.review.comments in (STAGE_CHECKS_PASSED, STAGE_STRESS_PASSED)
    assert scenario.review.status == "pending"
    assert scenario.review.stress_test is not None
    assert scenario.review.stress_test.passed is True

    mark_reviewed(scenario, reviewer="alice", approved=True)
    assert scenario.review.status == "approved"
    assert scenario.review.reviewer == "alice"
    assert scenario.review.reviewed_at is not None


async def test_model_routing_brain_vs_review(fake_client, telco_use_case, config):
    await generate_pool(GenClients(brain=fake_client), telco_use_case, config)
    by_marker: dict[str, set[str]] = {}
    for call in fake_client.calls:
        system = call.config.system_instruction or ""
        marker = system.split("\n", 1)[0]
        by_marker.setdefault(marker, set()).add(call.model)
    assert by_marker[JOINTGEN_STAGE_MARKER] == {"gemini-3.5-flash"}  # brain default
    assert by_marker[ADVERSARIAL_STAGE_MARKER] == {"gemini-3.1-pro-preview"}
    assert by_marker[STRESS_STAGE_MARKER] == {"fake-pro"}  # config override


async def test_two_passing_singles_are_visible_to_multi_stage(
    fake_client, telco_use_case, tmp_path
):
    """Regression: production shape n_single=2 (both pass), n_multi=3.

    The multi stage snapshots ``singles`` after the single loop completes.
    When both singles are in the pool, the multi loop must attempt composition
    for every multi slot — never auto-discard with 'fewer than 2 consistency-
    passing single-intent scenarios'.  That reason can only appear when
    len(singles) < 2, which contradicts passed_consistency >= 2 from singles.
    """
    config = GenConfig(
        n_single=2,
        n_multi=3,
        n_adversarial=0,
        multi_k=2,
        max_attempts=2,
        stress_models=["fake-pro"],
        output_dir=str(tmp_path / "pool"),
    )
    report = await generate_pool(GenClients(brain=fake_client), telco_use_case, config)

    # Both single slots must have passed consistency.
    singles_passed = sum(
        1 for sid in report.scenario_ids if "multi" not in sid and "adversarial" not in sid
    )
    assert singles_passed >= 2, (
        f"Expected >= 2 pooled singles, got {singles_passed}; report.counts={report.counts}"
    )

    # No multi slot may have been discarded with the 'fewer than 2 singles' reason —
    # that would mean the multi stage couldn't see the two consistency-passing singles.
    forbidden_reason = "fewer than 2 consistency-passing single-intent scenarios"
    bad_discards = [d for d in report.discards if forbidden_reason in d.reason]
    assert not bad_discards, (
        f"Multi stage auto-discarded {len(bad_discards)} slot(s) with "
        f"'{forbidden_reason}' despite 2 passing singles in pool: {bad_discards}"
    )

    # All 3 multi slots must have caused a compose call (stage 4 attempted).
    compose_calls = [
        c
        for c in fake_client.calls
        if COMPOSE_STAGE_MARKER in (getattr(c.config, "system_instruction", "") or "")
    ]
    assert len(compose_calls) == 3, (
        f"Expected 3 compose calls for 3 multi slots, got {len(compose_calls)}"
    )
