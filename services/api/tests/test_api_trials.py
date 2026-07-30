"""/trials/{id}: drill-down row + artifact links (StorageLinker modes)."""

from api import FakeGcsLinker, GcsStorageLinker, create_app
from api_fixtures import RUN_ID


async def test_trial_detail_full_row(client, seeded):
    _, msgs = seeded
    tid = msgs[0]["trial_id"]
    body = (await client.get(f"/trials/{tid}")).json()
    assert body["trial_id"] == tid
    assert body["run_id"] == RUN_ID
    assert body["state"] == "scored"
    assert body["condition"] in ("clean", "noise")
    assert body["end_reason"] == "goal_resolved"
    assert set(body["scores"]) >= {"task_completion", "faithfulness", "rationales"}
    assert body["scores"]["rationales"]["faithfulness"].startswith("fully grounded")
    assert body["gate"]["verdict"] == "score"
    assert body["usage"]["input_tokens"] == 1000


async def test_trial_404(client):
    assert (await client.get("/trials/nope")).status_code == 404
    assert (await client.get("/trials/nope/artifacts")).status_code == 404


async def test_artifact_links_local_mode(client, seeded):
    _, msgs = seeded
    tid = msgs[0]["trial_id"]
    body = (await client.get(f"/trials/{tid}/artifacts")).json()
    assert body["signing"] == "none-local"
    assert set(body["links"]) == {"user_wav", "agent_wav", "audit_log", "bus_events", "final_db"}
    assert body["links"]["user_wav"] == f"artifacts/{tid}/user.wav"


async def test_artifact_links_fake_gcs_mode(store, seeded):
    import httpx

    _, msgs = seeded
    tid = msgs[0]["trial_id"]
    app = create_app(store=store, storage_linker=FakeGcsLinker(bucket="eval-artifacts"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        body = (await client.get(f"/trials/{tid}/artifacts")).json()
    assert body["signing"] == "fake-gcs"
    assert body["links"]["user_wav"] == (
        "http://localhost:4443/storage/v1/b/eval-artifacts/o/"
        f"artifacts%2F{tid}%2Fuser.wav?alt=media"
    )


async def test_artifact_links_real_gcs_mode(store, seeded):
    import httpx

    class StubGcsStorageLinker(GcsStorageLinker):
        def __init__(self) -> None:
            pass

        def link(self, ref: str) -> str:
            return f"https://storage.example/{ref}"

    _, msgs = seeded
    tid = msgs[0]["trial_id"]
    app = create_app(store=store, storage_linker=StubGcsStorageLinker())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        body = (await client.get(f"/trials/{tid}/artifacts")).json()
    assert body["signing"] == "gcs-v4"
