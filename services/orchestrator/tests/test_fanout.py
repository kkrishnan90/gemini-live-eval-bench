"""Fan-out plan: counts, deterministic ids, condition expansion."""

from __future__ import annotations

from orchestrator import plan_trials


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
    assert msg == {
        "trial_id": "run-1-cfgA-scn1-clean-t0",
        "run_id": "run-1",
        "scenario_id": "scn1",
        "agent_config_id": "cfgA",
        "perturbation_id": None,
        "trial_index": 0,
    }


def test_fanout_override_subsets(sample_run):
    msgs = plan_trials(sample_run, scenarios=["scn1"], configs=["cfgA"])
    assert len(msgs) == 3  # 2 clean + 1 perturbed
    assert all(m["scenario_id"] == "scn1" and m["agent_config_id"] == "cfgA" for m in msgs)
