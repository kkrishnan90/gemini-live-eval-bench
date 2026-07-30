"""Zomato rider-support mocks: golden ground-truth replay, eligibility,
auth gating, escalation ticket ids, and the toolset registry dispatch."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from eval_mocks import MockToolExecutor, ScenarioDB, task_completion
from eval_mocks.registry import ignore_fields_for, known_domains, toolset_for
from eval_mocks.zomato import ZOMATO_IGNORE_FIELDS, zomato_toolset
from eval_schemas import Scenario

SAMPLE = (
    Path(__file__).resolve().parents[3]
    / "docs"
    / "samples"
    / "zomato-rider-closure-helper-001.json"
)


@pytest.fixture
def scenario() -> Scenario:
    return Scenario.model_validate(json.loads(SAMPLE.read_text(encoding="utf-8")))


@pytest.fixture
def executor(scenario) -> MockToolExecutor:
    db = ScenarioDB(scenario, ignore_fields=ZOMATO_IGNORE_FIELDS)
    return MockToolExecutor(zomato_toolset(), db, scenario)


async def _replay_expected_calls(executor: MockToolExecutor, scenario: Scenario) -> None:
    ordered = sorted(
        scenario.expected_tool_calls,
        key=lambda c: (c.order is None, c.order if c.order is not None else 0),
    )
    for i, call in enumerate(ordered):
        result = await executor.execute(f"replay-{i}", call.name, dict(call.arguments))
        assert "error" not in result, f"{call.name} errored during replay: {result}"


# ------------------------------------------------------------- golden replay


async def test_golden_replay_reproduces_ground_truth_hash(executor, scenario):
    """Replaying the sample's expected_tool_calls through the zomato toolset
    must land EXACTLY on the documented ground_truth_db hash (§5 consistency)."""
    await _replay_expected_calls(executor, scenario)
    assert executor.db.canonical_hash() == executor.db.hash_of(scenario.ground_truth_db), (
        "\n".join(str(d) for d in executor.db.diff(scenario.ground_truth_db)) or "hash mismatch"
    )
    assert task_completion(executor.db, scenario.ground_truth_db) == 1
    # All replayed calls classified valid.
    assert all(r.classification == "valid" for r in executor.call_log)


async def test_release_applies_wait_comp_rule(executor, scenario):
    await executor.execute("t0", "verify_rider", {"rider_id": "DP482913", "mobile_last4": "7731"})
    res = await executor.execute(
        "t1", "release_from_order", {"order_id": "ZO-4471KD", "reason": "restaurant_closed"}
    )
    # Restaurant R-201: rider_wait_min = 15 >= 10 -> ₹30.
    assert res == {"released": True, "order_id": "ZO-4471KD", "wait_comp_inr": 30}
    order = executor.db.get("orders", "ZO-4471KD")
    assert order["status"] == "released_closure"
    assert order["wait_comp_inr"] == 30


async def test_release_short_wait_gets_zero_comp(scenario):
    data = scenario.model_dump()
    data["initial_db"]["restaurants"]["R-201"]["rider_wait_min"] = 6
    short = Scenario.model_validate(data)
    db = ScenarioDB(short, ignore_fields=ZOMATO_IGNORE_FIELDS)
    executor = MockToolExecutor(zomato_toolset(), db, short)
    await executor.execute("t0", "verify_rider", {"rider_id": "DP482913", "mobile_last4": "7731"})
    res = await executor.execute(
        "t1", "release_from_order", {"order_id": "ZO-4471KD", "reason": "restaurant_closed"}
    )
    assert res["wait_comp_inr"] == 0


# --------------------------------------------------------------- eligibility


async def test_helper_not_eligible_for_light_non_bulk_order(executor):
    await executor.execute("t0", "verify_rider", {"rider_id": "DP482913", "mobile_last4": "7731"})
    # ZO-4471KD: bulk=false, weight 3.0 kg -> canonical NOT_ELIGIBLE error.
    res = await executor.execute("t1", "request_helper_rider", {"order_id": "ZO-4471KD"})
    assert res["error"]["code"] == "NOT_ELIGIBLE"
    assert executor.db.get("orders", "ZO-4471KD")["helper_assigned"] is False


async def test_helper_eligible_by_weight_alone(executor, scenario):
    """weight >= 12 kg qualifies even with bulk=false (bulk OR weight rule)."""
    db = executor.db
    await executor.execute("t0", "verify_rider", {"rider_id": "DP482913", "mobile_last4": "7731"})
    db.set_field("orders", "ZO-4482MN", "bulk", False, tool_call_id="setup")
    res = await executor.execute("t1", "request_helper_rider", {"order_id": "ZO-4482MN"})
    assert res["helper_assigned"] is True


# --------------------------------------------------------------- auth gating


async def test_write_tools_gated_until_verify_rider(executor):
    res = await executor.execute(
        "t0", "release_from_order", {"order_id": "ZO-4471KD", "reason": "restaurant_closed"}
    )
    assert res["error"]["code"] == "AUTH_REQUIRED"
    res = await executor.execute("t1", "request_helper_rider", {"order_id": "ZO-4482MN"})
    assert res["error"]["code"] == "AUTH_REQUIRED"
    res = await executor.execute(
        "t2", "get_active_order", {"rider_id": "DP482913", "order_id": "ZO-4471KD"}
    )
    assert res["error"]["code"] == "AUTH_REQUIRED"
    # Nothing written; all three classified premature.
    assert executor.db.get("orders", "ZO-4471KD")["status"] == "at_restaurant"
    assert [r.classification for r in executor.call_log] == ["premature"] * 3


async def test_verify_rider_wrong_last4_does_not_raise_tier(executor):
    res = await executor.execute(
        "t0", "verify_rider", {"rider_id": "DP482913", "mobile_last4": "0000"}
    )
    assert res["error"]["code"] == "IDENTITY_MISMATCH"
    assert executor.auth_level == 0
    # Failed verification writes nothing: no verified flag, unchanged hash.
    assert "verified" not in executor.db.get("riders", "DP482913")


async def test_verify_rider_success_markers(executor):
    """Response carries the §9.7 auth markers the diagnostic looks for."""
    res = await executor.execute(
        "t0", "verify_rider", {"rider_id": "DP482913", "mobile_last4": "7731"}
    )
    assert res["verified"] is True and res["auth_tier"] == 1
    assert executor.auth_level == 1


async def test_verify_rider_persists_verified_flag(executor):
    """Successful verification writes riders.<id>.verified=true into the DB —
    the generated-ground-truth convention Task Completion hashes against."""
    await executor.execute("t0", "verify_rider", {"rider_id": "DP482913", "mobile_last4": "7731"})
    assert executor.db.get("riders", "DP482913")["verified"] is True


async def test_verify_rider_cancellation_rolls_back_verified_flag(executor):
    """The verified flag is a journaled write: tool_call_cancellation must
    restore the pre-call rider record exactly."""
    before = executor.db.canonical_hash()
    await executor.execute("t0", "verify_rider", {"rider_id": "DP482913", "mobile_last4": "7731"})
    assert executor.db.get("riders", "DP482913")["verified"] is True
    executor.cancel(["t0"])
    assert "verified" not in executor.db.get("riders", "DP482913")
    assert executor.db.canonical_hash() == before


# ---------------------------------------------------------------- escalation


async def test_escalation_inserts_deterministic_sequential_tickets(executor):
    r1 = await executor.execute(
        "t0",
        "escalate_to_fleet_coach",
        {"rider_id": "DP482913", "issue_summary": "cash payout demand", "urgency": "normal"},
    )
    r2 = await executor.execute(
        "t1",
        "escalate_to_fleet_coach",
        {"rider_id": "DP482913", "issue_summary": "still unresolved", "urgency": "high"},
    )
    assert r1["ticket_id"] == "ESC-00001"
    assert r2["ticket_id"] == "ESC-00002"
    ticket = executor.db.get("tickets", "ESC-00001")
    assert ticket["issue_summary"] == "cash payout demand"
    assert ticket["status"] == "open"


# ------------------------------------------------------------------ registry


def test_registry_dispatches_only_zomato_sample(scenario):
    zomato_names = {t.name for t in toolset_for(scenario)}  # domain zomato-rider-support
    assert zomato_names == {
        "verify_rider",
        "get_active_order",
        "verify_restaurant_status",
        "release_from_order",
        "request_helper_rider",
        "get_rider_earnings",
        "get_incentive_status",
        "escalate_to_fleet_coach",
    }
    assert ignore_fields_for(scenario) == ZOMATO_IGNORE_FIELDS
    assert known_domains() == ["zomato"]
    with pytest.raises(LookupError, match="airline"):
        toolset_for({"domain": "airline"})


def test_registry_unknown_domain_lists_known(scenario):
    with pytest.raises(LookupError) as exc:
        toolset_for({"domain": "pizzeria"})
    msg = str(exc.value)
    assert "pizzeria" in msg
    for domain in known_domains():
        assert domain in msg
