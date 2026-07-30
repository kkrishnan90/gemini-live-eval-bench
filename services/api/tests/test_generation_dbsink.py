"""Shared-schema contract proof: scenario_gen.dbsink's raw-SQL writes land in
the api-owned tables (api.db_ext) and read back through the api routes.

dbsink deliberately does not import the api package — these tests are the
guardrail that keeps the two schema definitions in lockstep.
"""

from __future__ import annotations

import httpx
import pytest
from api import create_app
from api.db_ext import ApiStore
from eval_schemas import Scenario
from scenario_gen.dbsink import DbSink, effective_database_url


def make_scenario(scenario_id: str = "gen-scn-1") -> Scenario:
    return Scenario(
        scenario_id=scenario_id,
        domain="telco",
        intent_type="single",
        user_goal="Upgrade account AC123 to premium",
        persona_id="persona-standard",
    )


@pytest.fixture
def sink(store) -> DbSink:
    # same engine => same sqlite file => same tables the api serves from
    return DbSink(store.engine)


async def test_dbsink_scenario_readable_through_api_scenarios_route(store, sink):
    scenario = make_scenario()
    await sink.insert_scenario(scenario)

    app = create_app(store=store)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        listed = (await client.get("/scenarios")).json()
        assert [e["scenario"]["scenario_id"] for e in listed] == ["gen-scn-1"]
        one = (await client.get("/scenarios/gen-scn-1")).json()
        assert one["status"] == "pending"  # fresh pipeline output awaits review
        assert Scenario.model_validate(one["scenario"]) == scenario

        # and the studio review flow works on a dbsink-inserted row
        reviewed = await client.post(
            "/scenarios/gen-scn-1/review", json={"action": "approve", "reviewer": "qa"}
        )
        assert reviewed.status_code == 200
        assert reviewed.json()["status"] == "approved"


async def test_dbsink_generation_job_transitions(store, sink):
    api_store = ApiStore(store.engine)
    await api_store.create_generation_job("job-1", {"use_case": {}})

    await sink.set_job_status("job-1", "running")
    row = await api_store.get_generation_job("job-1")
    assert row["status"] == "running"
    assert row["counts"] is None and row["error"] is None

    counts = {"generated": 3, "passed_consistency": 2, "discarded": 1, "stress_passed": 1}
    await sink.set_job_status("job-1", "done", counts=counts)
    row = await api_store.get_generation_job("job-1")
    assert row["status"] == "done"
    assert row["counts"] == counts

    await sink.set_job_status("job-1", "failed", error="mock compile error")
    row = await api_store.get_generation_job("job-1")
    assert row["status"] == "failed"
    assert row["error"] == "mock compile error"
    assert row["counts"] is None


def test_effective_database_url_merges_password_like_orchestrator():
    url = "postgresql+asyncpg://eval@localhost/eval?host=/cloudsql/x"
    assert (
        effective_database_url(url, "s3cr@t/pw")
        == "postgresql+asyncpg://eval:s3cr%40t%2Fpw@localhost/eval?host=/cloudsql/x"
    )
    # URL already carries a password / no password provided → untouched
    withpw = "postgresql+asyncpg://eval:pw@localhost/eval"
    assert effective_database_url(withpw, "other") == withpw
    assert effective_database_url(url, None) == url


async def test_insert_scenario_skips_existing_row(store, sink):
    """Regression: deterministic generated ids collide on regeneration; the
    sink must skip (existing row wins — it may carry review state), not fail
    the whole batch with an IntegrityError."""
    api_store = ApiStore(store.engine)
    scenario = make_scenario()
    assert await sink.insert_scenario(scenario) is True
    # simulate review having progressed on the stored row
    await api_store.review_scenario(scenario.scenario_id, approved=True, reviewer="qa")
    mutated = scenario.model_copy(update={"user_goal": "changed goal"})
    assert await sink.insert_scenario(mutated) is False
    row = await api_store.get_scenario(scenario.scenario_id)
    assert row["status"] == "approved"  # untouched
    assert row["payload"]["user_goal"] == scenario.user_goal  # original wins
