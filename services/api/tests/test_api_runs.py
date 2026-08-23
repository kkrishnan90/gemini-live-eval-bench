"""/runs: create + estimate + launch stub, list/detail, threshold recompute."""

import pytest
from api_fixtures import RUN_ID, sample_api_run

pytestmark = pytest.mark.usefixtures("stored_scenarios")


async def test_create_run_persists_estimates_and_launches(client, launched_msgs, stored_configs):
    run = sample_api_run().model_copy(update={"run_id": "run-new"})
    resp = await client.post("/runs?launch=true&avg_minutes=5.0", json=run.model_dump(mode="json"))
    assert resp.status_code == 201, resp.text
    body = resp.json()
    # 2 configs x 3 scenarios x (k_clean=3 + 1 pert x 3) = 36
    assert body["trials_planned"] == 36
    assert body["launched"] is True
    assert body["estimate"]["trials"] == 36
    assert body["estimate"]["total_usd"] > 0
    assert len(launched_msgs) == 1 and len(launched_msgs[0]) == 36

    detail = (await client.get("/runs/run-new")).json()
    assert detail["payload"]["estimates"]["trials"] == 36
    assert detail["payload"]["simulator_config"]["backend"] == "gemini_tts"
    assert len(detail["payload"]["simulator_config_hash"]) == 64
    assert detail["trials"] == 36
    assert detail["states"]["queued"] == 36


async def test_create_duplicate_run_conflicts(client, seeded, stored_configs):
    run, _ = seeded
    resp = await client.post("/runs", json=run.model_dump(mode="json"))
    assert resp.status_code == 409


async def test_create_run_validates_payload(client):
    resp = await client.post("/runs", json={"run_id": "x", "bogus": True})
    assert resp.status_code == 422


async def test_create_run_snapshots_live_native_simulator(client, stored_configs):
    run = sample_api_run().model_copy(update={"run_id": "run-live-simulator"})
    payload = run.model_dump(mode="json")
    payload["simulator_config"] = {
        "backend": "gemini_live_native",
        "model": "gemini-live-2.5-flash-native-audio",
        "support_tier": "official",
        "voice": "Aoede",
        "language_code": "hi-IN",
        "interaction_mode": "naturalistic",
        "vad_mode": "automatic",
        "state_driver": "function_tool",
        "condition_evidence_mode": "model_claim_experimental",
        "evidence_contract_version": "model-claim-v1",
        "affective_dialog": True,
        "proactive_audio": False,
        "temperature": None,
        "seed": 42,
        "simulator_release": "vertex-live-native-v1",
        "feature_flags": {
            "live_native_enabled": True,
            "affective_dialog_enabled": True,
            "proactive_audio_enabled": False,
            "transactional_prefetch_enabled": False,
        },
    }
    payload.pop("simulator_config_hash", None)
    resp = await client.post("/runs", json=payload)
    assert resp.status_code == 201, resp.text
    estimate = resp.json()["estimate"]
    assert estimate["simulator_backend"] == "gemini_live_native"
    assert estimate["simulator_billed_input_tokens_per_trial"] > 0
    assert estimate["simulator_output_tokens_per_trial"] > 0

    stored = (await client.get("/runs/run-live-simulator")).json()["payload"]
    assert stored["simulator_config"] == payload["simulator_config"]
    assert len(stored["simulator_config_hash"]) == 64


async def test_create_run_rejects_unknown_agent_config_without_persisting(client):
    run = sample_api_run().model_copy(update={"run_id": "run-missing-config"})
    resp = await client.post("/runs?launch=true", json=run.model_dump(mode="json"))
    assert resp.status_code == 422
    assert "cfgA" in resp.json()["detail"]
    assert (await client.get("/runs/run-missing-config")).status_code == 404


async def test_list_runs_with_counters(client, seeded):
    rows = (await client.get("/runs")).json()
    row = next(r for r in rows if r["run_id"] == RUN_ID)
    assert row["trials"] == 36
    assert row["states"]["scored"] == 36
    assert row["failed_infra"] == 0


async def test_get_run_404(client):
    assert (await client.get("/runs/nope")).status_code == 404


async def test_recompute_thresholds_changes_passes_not_scores(client, seeded):
    """§10: changed thresholds recompute aggregates from stored raw scores;
    the raw scores themselves are immutable."""
    _, msgs = seeded
    s3_trial = next(
        m["trial_id"]
        for m in msgs
        if m["agent_config_id"] == "cfgA"
        and m["scenario_id"] == "s3"
        and m["perturbation_id"] is None
    )
    before = (await client.get(f"/trials/{s3_trial}")).json()
    assert before["scores"]["faithfulness"] == 0.4

    resp = await client.post(
        f"/runs/{RUN_ID}/recompute-thresholds",
        json={"overrides": {"faithfulness": 0.3}, "resamples": 0},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["thresholds"]["faithfulness"] == 0.3

    # the cfgA s3 clean trials flipped to eva_a pass
    flipped = [t for t in body["per_trial"] if t["trial_id"] == s3_trial]
    assert flipped and flipped[0]["eva_a"] is True

    # cfgA clean aggregate: pass@1 = 8/9, pass@k = 1, pass^3 = 62/81
    cell = next(
        c for c in body["cells"] if c["agent_config_id"] == "cfgA" and c["condition"] == "clean"
    )
    assert cell["eva_a"]["pass@1"] == pytest.approx(8 / 9)
    assert cell["eva_a"]["pass@k"] == pytest.approx(1.0)
    assert cell["eva_a"]["pass^k"] == pytest.approx(62 / 81)

    # raw scores untouched; new thresholds persisted on the run payload
    after = (await client.get(f"/trials/{s3_trial}")).json()
    assert after["scores"] == before["scores"]
    detail = (await client.get(f"/runs/{RUN_ID}")).json()
    assert detail["payload"]["thresholds"]["faithfulness"] == 0.3


async def test_recompute_rejects_unknown_metric(client, seeded):
    resp = await client.post(
        f"/runs/{RUN_ID}/recompute-thresholds", json={"overrides": {"vibes": 0.9}}
    )
    assert resp.status_code == 422
