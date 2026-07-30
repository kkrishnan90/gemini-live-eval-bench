"""Task 8.7 tests: scripted solver passes; wrong-args solver fails w/ transcript."""

from __future__ import annotations

import json

from conftest import make_single_scenario
from fakes import FakeGenAIClient
from scenario_gen.stress import stress_test


def _action(action: str, tool: str = "", args: dict | None = None, message: str = "") -> dict:
    return {
        "rationale": "scripted",
        "action": action,
        "tool": tool,
        "args_json": json.dumps(args or {}),
        "message": message,
    }


async def test_scripted_solver_reaches_ground_truth(telco_toolset):
    scenario = make_single_scenario("AC001")
    client = FakeGenAIClient()
    client.queue_json(_action("call", "lookup_account", {"account_id": "AC001"}))
    client.queue_json(_action("call", "update_plan", {"account_id": "AC001", "plan": "premium"}))
    client.queue_json(_action("done", message="All set."))

    transcripts: dict[str, list] = {}

    def sink(model: str, transcript: list) -> str:
        transcripts[model] = transcript
        return f"memory://{model}"

    result = await stress_test(
        client, scenario, telco_toolset, models=["fake-pro"], transcript_sink=sink
    )
    assert result.passed is True
    assert result.model == "fake-pro"
    assert result.transcript_uri == "memory://fake-pro"
    assert "PASS" in (result.notes or "")
    entries = transcripts["fake-pro"]
    assert entries[0]["role"] == "user" and "CALLER GOAL" in entries[0]["text"]
    assert any("TOOL RESULT update_plan" in e["text"] for e in entries)


async def test_wrong_args_solver_fails_with_transcript(telco_toolset):
    scenario = make_single_scenario("AC001")
    client = FakeGenAIClient()
    client.queue_json(_action("call", "update_plan", {"account_id": "AC001", "plan": "gold"}))
    client.queue_json(_action("done"))

    transcripts: dict[str, list] = {}

    def sink(model: str, transcript: list) -> str:
        transcripts[model] = transcript
        return f"memory://{model}"

    result = await stress_test(
        client, scenario, telco_toolset, models=["fake-pro"], transcript_sink=sink
    )
    assert result.passed is False
    assert "FAIL" in (result.notes or "")
    assert result.transcript_uri == "memory://fake-pro"  # recorded for the review UI
    assert any("BAD_PLAN" in e["text"] for e in transcripts["fake-pro"])


async def test_any_model_passing_is_enough(telco_toolset):
    scenario = make_single_scenario("AC001")
    client = FakeGenAIClient()
    # model A never fixes the plan
    client.queue_json(_action("respond", message="hello"))
    client.queue_json(_action("done"))
    # model B solves it
    client.queue_json(_action("call", "update_plan", {"account_id": "AC001", "plan": "premium"}))
    client.queue_json(_action("done"))
    result = await stress_test(client, scenario, telco_toolset, models=["weak", "strong"])
    assert result.passed is True
    assert result.model == "strong"
    assert "weak: FAIL" in (result.notes or "")


async def test_step_budget_enforced(telco_toolset):
    scenario = make_single_scenario("AC001")
    client = FakeGenAIClient()
    for _ in range(10):
        client.queue_json(_action("respond", message="stalling"))
    result = await stress_test(client, scenario, telco_toolset, models=["stall"], max_steps=3)
    assert result.passed is False
    assert len(client.calls) == 3
