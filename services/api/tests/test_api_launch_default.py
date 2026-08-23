"""Production launch default (G1) env matrix + the 502 / republish paths."""

from __future__ import annotations

import httpx
import pytest
from api import create_app
from api_fixtures import sample_api_run
from eval_evidence import evidence_instrument_identity, evidence_instrument_series_key

pytestmark = pytest.mark.usefixtures("stored_scenarios")


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture
def published(monkeypatch):
    """Fake orchestrator.fanout.publish_trials capturing the lazy default's
    calls (the closure resolves the symbol at publish time)."""
    calls: list[dict] = []

    def fake_publish(messages, *, project=None, topic_id=None, publisher=None, timeout=10.0):
        calls.append({"messages": messages, "project": project, "topic_id": topic_id})
        return len(messages)

    import orchestrator.fanout

    monkeypatch.setattr(orchestrator.fanout, "publish_trials", fake_publish)
    return calls


async def test_project_env_defaults_to_pubsub_publish(
    store, stored_configs, monkeypatch, published
):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj-x")
    monkeypatch.setenv("TRIALS_TOPIC", "custom-trials-topic")
    monkeypatch.delenv("DISABLE_LAUNCH", raising=False)
    app = create_app(store=store)

    run = sample_api_run().model_copy(update={"run_id": "run-prod"})
    async with _client(app) as client:
        resp = await client.post("/runs?launch=true", json=run.model_dump(mode="json"))
    assert resp.status_code == 201, resp.text
    assert resp.json()["launched"] is True
    assert len(published) == 1
    assert published[0]["project"] == "proj-x"
    assert published[0]["topic_id"] == "custom-trials-topic"
    assert len(published[0]["messages"]) == 36


async def test_disable_launch_env_keeps_launch_off(store, stored_configs, monkeypatch, published):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj-x")
    monkeypatch.setenv("DISABLE_LAUNCH", "1")
    app = create_app(store=store)

    run = sample_api_run().model_copy(update={"run_id": "run-disabled"})
    async with _client(app) as client:
        resp = await client.post("/runs?launch=true", json=run.model_dump(mode="json"))
    assert resp.status_code == 201
    assert resp.json()["launched"] is False  # truthful: nothing was published
    assert published == []


async def test_no_project_env_dev_mode_launched_false(
    store, stored_configs, monkeypatch, published
):
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("DISABLE_LAUNCH", raising=False)
    app = create_app(store=store)

    run = sample_api_run().model_copy(update={"run_id": "run-dev"})
    async with _client(app) as client:
        resp = await client.post("/runs?launch=true", json=run.model_dump(mode="json"))
    assert resp.status_code == 201
    assert resp.json()["launched"] is False
    assert published == []


async def test_publish_failure_is_502_and_rows_stay_queued(store, stored_configs):
    def broken_launch(messages):
        raise RuntimeError("topic unreachable")

    app = create_app(store=store, launch=broken_launch)
    run = sample_api_run().model_copy(update={"run_id": "run-502"})
    async with _client(app) as client:
        resp = await client.post("/runs?launch=true", json=run.model_dump(mode="json"))
        assert resp.status_code == 502
        assert "republish=true" in resp.json()["detail"]
        # Rows persisted queued despite the failed publish.
        detail = (await client.get("/runs/run-502")).json()
        assert detail["states"]["queued"] == 36


async def test_republish_flag_republishes_queued_duplicate(store, stored_configs):
    launches: list[list[dict]] = []
    app = create_app(store=store, launch=launches.append)
    run = sample_api_run().model_copy(update={"run_id": "run-repub"})
    payload = run.model_dump(mode="json")
    async with _client(app) as client:
        assert (await client.post("/runs", json=payload)).status_code == 201
        assert launches == []  # created, never launched (simulates a lost publish)

        # Plain duplicate still conflicts.
        assert (await client.post("/runs?launch=true", json=payload)).status_code == 409

        resp = await client.post("/runs?launch=true&republish=true", json=payload)
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["launched"] is True and body["trials_planned"] == 36
    assert len(launches) == 1 and len(launches[0]) == 36
    sample = launches[0][0]
    assert set(sample) == {
        "trial_id",
        "run_id",
        "scenario_id",
        "agent_config_id",
        "perturbation_id",
        "trial_index",
        "seed",
        "condition_evidence_instrument",
        "simulator_config",
        "simulator_config_hash",
    }
    assert sample["simulator_config"] == run.simulator_config.model_dump(mode="json")
    assert sample["simulator_config_hash"] == run.simulator_config_hash
    assert sample["condition_evidence_instrument"] == evidence_instrument_identity(
        run.simulator_config
    ) | {
        "series_key": evidence_instrument_series_key(
            str(run.simulator_config_hash), run.simulator_config
        )
    }


async def test_republish_refused_when_any_trial_progressed(store, stored_configs):
    launches: list[list[dict]] = []
    app = create_app(store=store, launch=launches.append)
    run = sample_api_run().model_copy(update={"run_id": "run-repub-no"})
    payload = run.model_dump(mode="json")
    async with _client(app) as client:
        assert (await client.post("/runs", json=payload)).status_code == 201
        # One trial got consumed meanwhile.
        rows = await app.state.api_store.list_trials("run-repub-no")
        await store.transition(rows[0]["trial_id"], "queued", "running")

        resp = await client.post("/runs?launch=true&republish=true", json=payload)
        assert resp.status_code == 409
        assert "not all queued" in resp.json()["detail"]
    assert launches == []
