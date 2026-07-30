"""POST /scenarios/generate + GET /scenarios/generate/{job_id} (§14 kickoff).

All no-network: storage upload and Cloud Run Job trigger are injected fakes
(``create_app(job_trigger=…, contract_uploader=…)``); dev mode injects
neither and asserts the documented ``triggered: false`` behavior.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from api import create_app
from api.db_ext import ApiStore

VALID_CONTRACT: dict[str, Any] = {
    "use_case": {
        "name": "Telco support",
        "overview": "Callers manage their mobile accounts: lookup and plan changes.",
        "policies": ["Never change a plan without explicit confirmation."],
    },
    "agent_configs": [
        {
            "config_id": "baseline-v1",
            "system_instruction": "You are a telco support agent.",
            "tools": [
                {
                    "name": "lookup_account",
                    "description": "Look up an account by id.",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        }
    ],
}


class FakeUploader:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, job_id: str, contract: dict[str, Any]) -> str:
        self.calls.append((job_id, contract))
        return f"gs://test-bucket/generations/{job_id}/contract.json"


class FakeTrigger:
    def __init__(self, error: Exception | None = None) -> None:
        self.envs: list[dict[str, str]] = []
        self.error = error

    def __call__(self, env: dict[str, str]) -> None:
        if self.error is not None:
            raise self.error
        self.envs.append(env)


@pytest.fixture
def fake_uploader() -> FakeUploader:
    return FakeUploader()


@pytest.fixture
def fake_trigger() -> FakeTrigger:
    return FakeTrigger()


def make_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture
def wired_app(store, fake_uploader, fake_trigger):
    return create_app(store=store, job_trigger=fake_trigger, contract_uploader=fake_uploader)


async def test_kickoff_invalid_contract_422_with_error_list(wired_app, fake_trigger):
    async with make_client(wired_app) as client:
        resp = await client.post(
            "/scenarios/generate", json={"contract": {"bogus": True}, "n_single": 1}
        )
    assert resp.status_code == 422
    errors = resp.json()["detail"]["errors"]
    assert isinstance(errors, list) and errors
    assert any("use_case" in e for e in errors)
    assert fake_trigger.envs == []  # nothing was triggered


async def test_kickoff_creates_row_uploads_and_triggers(
    store, wired_app, fake_uploader, fake_trigger
):
    async with make_client(wired_app) as client:
        resp = await client.post(
            "/scenarios/generate",
            json={"contract": VALID_CONTRACT, "n_single": 2, "n_multi": 1, "n_adversarial": 1},
        )
        assert resp.status_code == 202
        body = resp.json()
        job_id = body["job_id"]
        assert body["triggered"] is True

        # contract uploaded for this job
        assert fake_uploader.calls == [(job_id, VALID_CONTRACT)]

        # Cloud Run Job triggered with the documented env overrides
        assert fake_trigger.envs == [
            {
                "GEN_JOB_ID": job_id,
                "GEN_CONTRACT_GCS": f"gs://test-bucket/generations/{job_id}/contract.json",
                "GEN_N_SINGLE": "2",
                "GEN_N_MULTI": "1",
                "GEN_N_ADVERSARIAL": "1",
            }
        ]

        # row persisted with the submitted contract; status advanced to running
        row = await ApiStore(store.engine).get_generation_job(job_id)
        assert row is not None
        assert row["contract"] == VALID_CONTRACT
        status = await client.get(f"/scenarios/generate/{job_id}")
        assert status.status_code == 200
        assert status.json()["status"] == "running"


async def test_status_roundtrip_done_with_counts_and_failed_with_error(store, wired_app):
    api_store = ApiStore(store.engine)
    async with make_client(wired_app) as client:
        kicked = await client.post("/scenarios/generate", json={"contract": VALID_CONTRACT})
        job_id = kicked.json()["job_id"]

        counts = {"generated": 4, "passed_consistency": 3, "discarded": 1, "stress_passed": 2}
        await api_store.set_generation_job_status(job_id, "done", counts=counts)
        done = (await client.get(f"/scenarios/generate/{job_id}")).json()
        assert done["status"] == "done"
        assert done["counts"] == counts
        assert done["error"] is None

        await api_store.set_generation_job_status(job_id, "failed", error="pipeline exploded")
        failed = (await client.get(f"/scenarios/generate/{job_id}")).json()
        assert failed["status"] == "failed"
        assert failed["error"] == "pipeline exploded"
        assert failed["counts"] is None


async def test_dev_mode_without_job_name_returns_triggered_false(store, monkeypatch):
    # no SCENARIO_GEN_JOB_NAME / ARTIFACTS_BUCKET env, no injected callables
    monkeypatch.delenv("SCENARIO_GEN_JOB_NAME", raising=False)
    monkeypatch.delenv("ARTIFACTS_BUCKET", raising=False)
    app = create_app(store=store)
    async with make_client(app) as client:
        resp = await client.post("/scenarios/generate", json={"contract": VALID_CONTRACT})
        assert resp.status_code == 202
        body = resp.json()
        assert body["triggered"] is False
        status = (await client.get(f"/scenarios/generate/{body['job_id']}")).json()
        assert status["status"] == "pending"  # nothing ran; row awaits manual pipeline


async def test_trigger_failure_marks_job_failed_and_502s(store, fake_uploader):
    app = create_app(
        store=store,
        job_trigger=FakeTrigger(error=RuntimeError("run_job denied")),
        contract_uploader=fake_uploader,
    )
    async with make_client(app) as client:
        resp = await client.post("/scenarios/generate", json={"contract": VALID_CONTRACT})
        assert resp.status_code == 502
        # the row records the failure (single fake-uploaded job in this app)
        job_id = fake_uploader.calls[0][0]
        status = (await client.get(f"/scenarios/generate/{job_id}")).json()
        assert status["status"] == "failed"
        assert "run_job denied" in status["error"]


async def test_status_unknown_job_404(wired_app):
    async with make_client(wired_app) as client:
        resp = await client.get("/scenarios/generate/no-such-job")
    assert resp.status_code == 404
