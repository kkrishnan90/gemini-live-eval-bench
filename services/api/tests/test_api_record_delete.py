"""PUT /trials/{id}/record + DELETE /runs/{id} (added in 87cf26a, previously untested).

Covers: state validation, aggregate consistency after overwrites, the
failed_infra exclusion rule (§10: failed_infra is run health, never quality
evidence), and run-deletion cascade (no orphaned trials/results served).
"""

import pytest
from api_fixtures import RUN_ID, passing_scores


def _cell(body, config_id, condition):
    return next(
        c
        for c in body["cells"]
        if c["agent_config_id"] == config_id and c["condition"] == condition
    )


async def test_record_rejects_invalid_state_with_422(client, seeded):
    """An unknown state must be a 422 validation error, not a 500."""
    _, msgs = seeded
    tid = msgs[0]["trial_id"]
    resp = await client.put(f"/trials/{tid}/record", json={"state": "bogus"})
    assert resp.status_code == 422
    assert "bogus" in resp.json()["detail"]


async def test_record_unknown_trial_404(client, seeded):
    resp = await client.put("/trials/nope/record", json={"state": "scored"})
    assert resp.status_code == 404


async def test_record_overwrite_is_reflected_in_results(client, seeded):
    """Results are computed from stored rows on every request, so an
    overwritten trial must change the aggregate immediately."""
    _, msgs = seeded
    # cfgA s1 clean t0 was a pass; flip it to a task_completion failure.
    tid = next(
        m["trial_id"]
        for m in msgs
        if m["agent_config_id"] == "cfgA"
        and m["scenario_id"] == "s1"
        and m["perturbation_id"] is None
        and m["trial_index"] == 0
    )
    resp = await client.put(
        f"/trials/{tid}/record",
        json={"state": "scored", "scores": passing_scores(task_completion=0.0)},
    )
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "trial_id": tid, "state": "scored"}

    body = (await client.get(f"/runs/{RUN_ID}/results?resamples=0")).json()
    cell = _cell(body, "cfgA", "clean")["eva_a"]
    # grid became s1=[0,1,1] s2=[1,0,1] s3=[0,0,0] -> pass@1 = 4/9
    assert cell["pass@1"] == pytest.approx(4 / 9)
    assert cell["n_trials"] == 9


async def test_recorded_failed_infra_trial_never_leaks_into_per_trial_or_rates(client, seeded):
    """failed_infra is run health, never quality evidence (§10): a trial
    re-recorded as failed_infra — even one that still carries stale scores —
    must vanish from BOTH the aggregate denominators and the per-trial drill
    records that the Results screen renders."""
    _, msgs = seeded
    tid = next(
        m["trial_id"]
        for m in msgs
        if m["agent_config_id"] == "cfgA"
        and m["scenario_id"] == "s1"
        and m["perturbation_id"] is None
        and m["trial_index"] == 0
    )
    resp = await client.put(f"/trials/{tid}/record", json={"state": "failed_infra"})
    assert resp.status_code == 200

    # Aggregate denominators exclude it: cfgA clean k_1 drops to 2.
    results = (await client.get(f"/runs/{RUN_ID}/results?resamples=0")).json()
    cell = _cell(results, "cfgA", "clean")["eva_a"]
    assert cell["n_trials"] == 8
    assert cell["ragged"] is True

    # The per-trial drill records (recompute endpoint) exclude it too.
    recomputed = (
        await client.post(
            f"/runs/{RUN_ID}/recompute-thresholds",
            json={"overrides": {}, "persist": False, "resamples": 0},
        )
    ).json()
    leaked = [t for t in recomputed["per_trial"] if t["trial_id"] == tid]
    assert leaked == [], "failed_infra trial leaked into per-trial pass records"
    # And its cells agree with GET /results on the same denominator.
    cell2 = _cell(recomputed, "cfgA", "clean")["eva_a"]
    assert cell2["n_trials"] == 8


async def test_delete_run_cascades_without_orphans(client, seeded):
    _, msgs = seeded
    tid = msgs[0]["trial_id"]
    resp = await client.delete(f"/runs/{RUN_ID}")
    assert resp.status_code == 204
    # No orphaned rows served afterwards.
    assert (await client.get(f"/runs/{RUN_ID}")).status_code == 404
    assert (await client.get(f"/trials/{tid}")).status_code == 404
    assert (await client.get(f"/runs/{RUN_ID}/results")).status_code == 404
    assert (await client.get(f"/runs/{RUN_ID}/results/deltas")).status_code == 404
    # Runs listing no longer mentions it.
    assert all(r["run_id"] != RUN_ID for r in (await client.get("/runs")).json())


async def test_delete_missing_run_404(client):
    assert (await client.delete("/runs/nope")).status_code == 404
