"""/runs: create + estimate + launch stub, list/detail, threshold recompute."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import sqlalchemy as sa
from api.evidence_gate import (
    EvidenceInstrumentError,
    snapshot_evidence_instrument,
    verified_run_series_key,
)
from api_fixtures import RUN_ID, sample_api_run, typed_speech_scenario_payload
from eval_evidence import evidence_instrument_series_key
from eval_schemas import SimulatorConfig
from orchestrator.db import runs

pytestmark = pytest.mark.usefixtures("stored_scenarios")

HISTORICAL_RUN = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "tests"
        / "fixtures"
        / "historical_run_pre_evidence_contract.json"
    ).read_text(encoding="utf-8")
)


def test_run_series_key_is_recomputed_from_the_immutable_snapshot() -> None:
    run = sample_api_run()
    snapshot_evidence_instrument(run)
    expected = evidence_instrument_series_key(str(run.simulator_config_hash), run.simulator_config)
    assert verified_run_series_key(run) == expected

    run.metadata["condition_evidence_instrument"]["series_key"] = "b" * 64
    with pytest.raises(EvidenceInstrumentError, match="series_key mismatch"):
        verified_run_series_key(run)


async def test_historical_pre_evidence_contract_run_detail_remains_readable(client, store):
    async with store.engine.begin() as connection:
        await connection.execute(
            sa.insert(runs).values(
                run_id=HISTORICAL_RUN["run_id"],
                payload=HISTORICAL_RUN,
                created_at=datetime.now(UTC),
            )
        )

    response = await client.get(f"/runs/{HISTORICAL_RUN['run_id']}")

    assert response.status_code == 200, response.text
    payload = response.json()["payload"]
    assert payload["simulator_config"]["condition_evidence_mode"] == "legacy_unclassified"
    assert payload["simulator_config_hash"] != HISTORICAL_RUN["simulator_config_hash"]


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


async def test_create_run_rejects_live_native_legacy_evidence_mode(client, stored_configs):
    payload = sample_api_run().model_dump(mode="json")
    payload["run_id"] = "run-live-legacy-refused"
    payload["simulator_config"].update(
        {
            "backend": "gemini_live_native",
            "simulator_release": "vertex-live-native-v1",
            "feature_flags": {"live_native_enabled": True},
        }
    )
    payload.pop("simulator_config_hash", None)

    response = await client.post("/runs", json=payload)

    assert response.status_code == 422
    assert all(
        any(
            violation["code"] == "live_native_requires_explicit_evidence_mode"
            for violation in scenario["violations"]
        )
        for scenario in response.json()["detail"]["scenarios"]
    )
    assert (await client.get("/runs/run-live-legacy-refused")).status_code == 404


async def test_create_run_rejects_unknown_agent_config_without_persisting(client):
    run = sample_api_run().model_copy(update={"run_id": "run-missing-config"})
    resp = await client.post("/runs?launch=true", json=run.model_dump(mode="json"))
    assert resp.status_code == 422
    assert "cfgA" in resp.json()["detail"]
    assert (await client.get("/runs/run-missing-config")).status_code == 404


def _run_payload_for_scenarios(run_id: str, scenario_ids: list[str], *, mode: str) -> dict:
    payload = sample_api_run().model_dump(mode="json")
    payload["run_id"] = run_id
    payload["scenario_set"] = scenario_ids
    payload["simulator_config"]["condition_evidence_mode"] = mode
    payload["simulator_config"]["evidence_contract_version"] = {
        "harness_evidence": "harness-evidence-v1",
        "model_claim_experimental": "model-claim-v1",
        "legacy_unclassified": "legacy-v1",
    }[mode]
    payload.pop("simulator_config_hash", None)
    return payload


async def _create_and_approve_typed_scenario(client, scenario_id: str) -> None:
    created = await client.post("/scenarios", json=typed_speech_scenario_payload(scenario_id))
    assert created.status_code == 201, created.text
    approved = await client.post(
        f"/scenarios/{scenario_id}/review",
        json={"action": "approve", "reviewer": "api-test"},
    )
    assert approved.status_code == 200, approved.text


async def test_harness_run_rejects_legacy_scenario_before_estimate_or_fanout(
    client, launched_msgs, stored_configs, monkeypatch
):
    def unexpected_estimate(**_kwargs):
        raise AssertionError("cost estimation must not run for invalid evidence")

    monkeypatch.setattr("api.routers.runs.estimate_run", unexpected_estimate)
    payload = _run_payload_for_scenarios(
        "run-invalid-legacy-harness", ["s1"], mode="harness_evidence"
    )

    response = await client.post("/runs?launch=true", json=payload)

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["condition_evidence_mode"] == "harness_evidence"
    assert detail["scenarios"][0]["scenario_id"] == "s1"
    assert any(
        violation["code"] == "legacy_scenario_in_harness"
        for violation in detail["scenarios"][0]["violations"]
    )
    assert launched_msgs == []
    assert (await client.get("/runs/run-invalid-legacy-harness")).status_code == 404


async def test_harness_run_batch_validation_is_atomic(
    client, launched_msgs, stored_configs, monkeypatch
):
    await _create_and_approve_typed_scenario(client, "typed-batch-valid")

    def unexpected_estimate(**_kwargs):
        raise AssertionError("cost estimation must not run for an invalid batch")

    monkeypatch.setattr("api.routers.runs.estimate_run", unexpected_estimate)
    payload = _run_payload_for_scenarios(
        "run-invalid-batch",
        ["typed-batch-valid", "s1"],
        mode="harness_evidence",
    )

    response = await client.post("/runs?launch=true", json=payload)

    assert response.status_code == 422
    assert [row["scenario_id"] for row in response.json()["detail"]["scenarios"]] == ["s1"]
    assert launched_msgs == []
    assert (await client.get("/runs/run-invalid-batch")).status_code == 404


async def test_valid_harness_run_persists_instrument_snapshot(client, stored_configs):
    await _create_and_approve_typed_scenario(client, "typed-run-valid")
    payload = _run_payload_for_scenarios(
        "run-valid-harness", ["typed-run-valid"], mode="harness_evidence"
    )
    payload["metadata"] = {"condition_evidence_instrument": {"matcher_version": "spoofed"}}

    response = await client.post("/runs", json=payload)

    assert response.status_code == 201, response.text
    stored = (await client.get("/runs/run-valid-harness")).json()["payload"]
    identity = stored["metadata"]["condition_evidence_instrument"]
    assert identity == {
        "mode": "harness_evidence",
        "contract_version": "harness-evidence-v1",
        "matcher_applied": True,
        "matcher_version": "deterministic-speech-v1",
        "equivalence_table_version": "hi-en-core-v1",
        "series_key": evidence_instrument_series_key(
            stored["simulator_config_hash"],
            SimulatorConfig.model_validate(stored["simulator_config"]),
        ),
    }


async def test_typed_scenario_remains_available_to_experimental_series(client, stored_configs):
    await _create_and_approve_typed_scenario(client, "typed-experimental")
    payload = _run_payload_for_scenarios(
        "run-typed-experimental",
        ["typed-experimental"],
        mode="model_claim_experimental",
    )

    response = await client.post("/runs", json=payload)

    assert response.status_code == 201, response.text
    stored = (await client.get("/runs/run-typed-experimental")).json()["payload"]
    identity = stored["metadata"]["condition_evidence_instrument"]
    assert identity["mode"] == "model_claim_experimental"
    assert identity["contract_version"] == "model-claim-v1"
    assert identity["matcher_applied"] is False
    assert identity["series_key"] == evidence_instrument_series_key(
        stored["simulator_config_hash"],
        SimulatorConfig.model_validate(stored["simulator_config"]),
    )


async def test_run_rejects_condition_evidence_version_mismatch(client, stored_configs):
    await _create_and_approve_typed_scenario(client, "typed-version")
    payload = _run_payload_for_scenarios(
        "run-version-mismatch", ["typed-version"], mode="harness_evidence"
    )
    payload["simulator_config"]["evidence_contract_version"] = "legacy-v1"

    response = await client.post("/runs", json=payload)

    assert response.status_code == 422
    violations = response.json()["detail"]["scenarios"][0]["violations"]
    assert any(v["code"] == "evidence_contract_version_mismatch" for v in violations)
    assert (await client.get("/runs/run-version-mismatch")).status_code == 404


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
