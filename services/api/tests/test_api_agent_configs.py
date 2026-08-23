"""/agent-configs CRUD + POST /runs with inline agent_configs upsert."""

from __future__ import annotations

import pytest
from api_fixtures import sample_api_run
from eval_schemas import AgentConfig, ToolDef

pytestmark = pytest.mark.usefixtures("stored_scenarios")


def sample_config(config_id: str = "cfgA") -> AgentConfig:
    return AgentConfig(
        config_id=config_id,
        system_instruction="You are a helpful voice agent.",
        voice="Kore",
        language="hi-IN",
        tools=[
            ToolDef(
                name="verify_rider",
                description="Verify rider identity",
                parameters={"type": "object", "properties": {"rider_id": {"type": "string"}}},
            )
        ],
    )


async def test_put_get_list_agent_configs(client):
    cfg = sample_config("zomato-rider-hi-v1")
    resp = await client.put("/agent-configs/zomato-rider-hi-v1", json=cfg.model_dump(mode="json"))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["config"]["config_id"] == "zomato-rider-hi-v1"
    assert body["config"]["language"] == "hi-IN"
    assert body["updated_at"]

    got = await client.get("/agent-configs/zomato-rider-hi-v1")
    assert got.status_code == 200
    assert got.json()["config"] == body["config"]

    listing = await client.get("/agent-configs")
    assert [e["config"]["config_id"] for e in listing.json()] == ["zomato-rider-hi-v1"]


async def test_put_agent_config_upserts(client):
    cfg = sample_config("cfgX")
    await client.put("/agent-configs/cfgX", json=cfg.model_dump(mode="json"))
    updated = cfg.model_copy(update={"system_instruction": "v2 instruction"})
    resp = await client.put("/agent-configs/cfgX", json=updated.model_dump(mode="json"))
    assert resp.status_code == 200
    assert resp.json()["config"]["system_instruction"] == "v2 instruction"
    assert len((await client.get("/agent-configs")).json()) == 1


async def test_put_agent_config_id_mismatch_422(client):
    resp = await client.put(
        "/agent-configs/other-id", json=sample_config("cfgX").model_dump(mode="json")
    )
    assert resp.status_code == 422


async def test_put_agent_config_invalid_payload_422(client):
    resp = await client.put("/agent-configs/cfgX", json={"config_id": "cfgX", "bogus": 1})
    assert resp.status_code == 422


async def test_get_agent_config_404(client):
    assert (await client.get("/agent-configs/nope")).status_code == 404


async def test_create_run_with_inline_configs_upserts_and_launches(client, launched_msgs):
    """The wrapper body form: run + full agent_configs in ONE call."""
    run = sample_api_run().model_copy(update={"run_id": "run-with-configs"})
    body = {
        "run": run.model_dump(mode="json"),
        "agent_configs": [
            sample_config("cfgA").model_dump(mode="json"),
            sample_config("cfgB").model_dump(mode="json"),
        ],
        "launch": True,
    }
    resp = await client.post("/runs", json=body)
    assert resp.status_code == 201, resp.text
    created = resp.json()
    assert created["launched"] is True
    assert created["trials_planned"] == 36
    assert len(launched_msgs) == 1 and len(launched_msgs[0]) == 36

    listing = (await client.get("/agent-configs")).json()
    assert [e["config"]["config_id"] for e in listing] == ["cfgA", "cfgB"]


async def test_agent_config_model_field_roundtrip(client):
    """The API persists only the fixed evaluated model."""
    cfg = sample_config("cfg-fixed-model")
    resp = await client.put(
        "/agent-configs/cfg-fixed-model", json=cfg.model_dump(mode="json")
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["config"]["model"] == "gemini-live-2.5-flash-native-audio"


async def test_agent_config_legacy_preview_payload_normalizes(client):
    """Known historical payloads remain readable without varying the benchmark model."""
    payload = sample_config("cfg-legacy-model").model_dump(mode="json")
    payload["model"] = "gemini-3.5-flash-live-preview"
    resp = await client.put("/agent-configs/cfg-legacy-model", json=payload)
    assert resp.status_code == 200, resp.text
    assert resp.json()["config"]["model"] == "gemini-live-2.5-flash-native-audio"

    got = await client.get("/agent-configs/cfg-legacy-model")
    assert got.status_code == 200
    assert got.json()["config"]["model"] == "gemini-live-2.5-flash-native-audio"


async def test_agent_config_model_defaults_on_roundtrip(client):
    """A config stored without explicit model reads back the default."""
    # Omit 'model' from the JSON payload — server default fills it in.
    payload = {
        "config_id": "cfg-no-model",
        "system_instruction": "Hi.",
        "voice": "Kore",
        "language": "en-US",
        "tools": [],
    }
    resp = await client.put("/agent-configs/cfg-no-model", json=payload)
    assert resp.status_code == 200, resp.text
    assert resp.json()["config"]["model"] == "gemini-live-2.5-flash-native-audio"


async def test_create_run_wrapper_without_configs_or_launch(client, launched_msgs, stored_configs):
    run = sample_api_run().model_copy(update={"run_id": "run-wrapper-plain"})
    resp = await client.post("/runs", json={"run": run.model_dump(mode="json")})
    assert resp.status_code == 201, resp.text
    assert resp.json()["launched"] is False
    assert launched_msgs == []
    assert [
        entry["config"]["config_id"] for entry in (await client.get("/agent-configs")).json()
    ] == ["cfgA", "cfgB"]
