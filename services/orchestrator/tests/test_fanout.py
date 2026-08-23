"""Fan-out plan: counts, deterministic ids, condition expansion."""

from __future__ import annotations

import json
from pathlib import Path

from eval_evidence import evidence_instrument_identity
from eval_schemas import Run
from orchestrator import plan_trials
from orchestrator.consumer import _resolve_simulator_snapshot


def test_fanout_counts(sample_run):
    msgs = plan_trials(sample_run)
    # 2 configs x 3 scenarios x (k_clean=2 + 1 perturbation x k_perturbed=1)
    assert len(msgs) == 2 * 3 * (2 + 1 * 1) == 18
    clean = [m for m in msgs if m["perturbation_id"] is None]
    perturbed = [m for m in msgs if m["perturbation_id"] == "pert1"]
    assert len(clean) == 12 and len(perturbed) == 6


def test_fanout_ids_deterministic_and_unique(sample_run):
    msgs1 = plan_trials(sample_run)
    msgs2 = plan_trials(sample_run)
    assert msgs1 == msgs2  # same plan, byte for byte
    ids = [m["trial_id"] for m in msgs1]
    assert len(set(ids)) == len(ids)
    assert "run-1-cfgA-scn1-clean-t0" in ids
    assert "run-1-cfgA-scn1-clean-t1" in ids
    assert "run-1-cfgB-scn3-pert1-t0" in ids


def test_fanout_message_shape(sample_run):
    msg = plan_trials(sample_run)[0]
    expected = {
        "trial_id": "run-1-cfgA-scn1-clean-t0",
        "run_id": "run-1",
        "scenario_id": "scn1",
        "agent_config_id": "cfgA",
        "perturbation_id": None,
        "trial_index": 0,
        "seed": 9638605877418549018,
        "simulator_config": sample_run.simulator_config.model_dump(mode="json"),
        "simulator_config_hash": sample_run.simulator_config_hash,
    }
    assert msg == expected


def test_historical_run_normalizes_to_a_consumer_valid_outbound_snapshot():
    payload = json.loads(
        (
            Path(__file__).resolve().parents[3]
            / "tests"
            / "fixtures"
            / "historical_run_pre_evidence_contract.json"
        ).read_text(encoding="utf-8")
    )
    run = Run.model_validate(payload)

    message = plan_trials(run)[0]

    assert message["simulator_config_hash"] != payload["simulator_config_hash"]
    resolved_config, resolved_hash = _resolve_simulator_snapshot(message)
    assert resolved_config == run.simulator_config
    assert resolved_hash == run.simulator_config_hash


def test_fanout_copies_simulator_snapshot_per_message(sample_run):
    first, second = plan_trials(sample_run)[:2]
    assert first["simulator_config"] == second["simulator_config"]
    assert first["simulator_config"] is not second["simulator_config"]
    first["simulator_config"]["voice"] = "Puck"
    assert second["simulator_config"]["voice"] == "Kore"


def test_fanout_copies_condition_evidence_identity_per_message(sample_run):
    run = sample_run.model_copy(deep=True)
    identity = evidence_instrument_identity(run.simulator_config)
    run.metadata["condition_evidence_instrument"] = identity

    first, second = plan_trials(run)[:2]

    assert first["condition_evidence_instrument"] == identity
    assert first["condition_evidence_instrument"] is not second["condition_evidence_instrument"]
    first["condition_evidence_instrument"]["matcher_version"] = "tampered"
    assert second["condition_evidence_instrument"]["matcher_version"] == identity["matcher_version"]


def test_fanout_seeds_are_stable_and_independent(sample_run):
    first = plan_trials(sample_run)
    second = plan_trials(sample_run)
    assert [m["seed"] for m in first] == [m["seed"] for m in second]
    assert len({m["seed"] for m in first}) == len(first)


def test_fanout_override_subsets(sample_run):
    msgs = plan_trials(sample_run, scenarios=["scn1"], configs=["cfgA"])
    assert len(msgs) == 3  # 2 clean + 1 perturbed
    assert all(m["scenario_id"] == "scn1" and m["agent_config_id"] == "cfgA" for m in msgs)
