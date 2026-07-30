"""/runs/{id}/results + /results/deltas: exact §10 aggregates on seeded data."""

import pytest
from api_fixtures import RUN_ID


def _cell(body, config_id, condition):
    return next(
        c
        for c in body["cells"]
        if c["agent_config_id"] == config_id and c["condition"] == condition
    )


async def test_exact_aggregates_on_known_grid(client, seeded):
    resp = await client.get(f"/runs/{RUN_ID}/results?resamples=200&seed=1")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["thresholds"]["faithfulness"] == 0.5
    assert len(body["cells"]) == 4  # 2 configs x (clean, noise)

    # cfgA clean EVA-A: [1,1,1],[1,0,1],[0,0,0] -> 5/9, 2/3, 35/81, gap 19/81
    a = _cell(body, "cfgA", "clean")["eva_a"]
    assert a["pass@1"] == pytest.approx(5 / 9)
    assert a["pass@k"] == pytest.approx(2 / 3)
    assert a["pass^k"] == pytest.approx(35 / 81)
    assert a["reliability_gap"] == pytest.approx(19 / 81)
    assert (a["n_scenarios"], a["n_trials"], a["k"], a["ragged"]) == (3, 9, 3, False)
    for stat, (lo, hi) in a["ci"].items():
        point = {"pass@1": 5 / 9, "pass@k": 2 / 3, "pass^k": 35 / 81, "gap": 19 / 81}[stat]
        assert lo <= point <= hi

    # cfgB clean: everything passes
    b = _cell(body, "cfgB", "clean")["eva_a"]
    assert (b["pass@1"], b["pass@k"], b["pass^k"]) == (1.0, 1.0, 1.0)
    assert b["reliability_gap"] == 0.0

    # EVA-X passes everywhere, including under noise
    for config in ("cfgA", "cfgB"):
        for condition in ("clean", "noise"):
            x = _cell(body, config, condition)["eva_x"]
            assert x["pass@1"] == 1.0

    # cfgA under noise: EVA-A collapses
    noisy = _cell(body, "cfgA", "noise")["eva_a"]
    assert (noisy["pass@1"], noisy["pass@k"], noisy["pass^k"]) == (0.0, 0.0, 0.0)


async def test_results_deterministic_per_seed(client, seeded):
    one = (await client.get(f"/runs/{RUN_ID}/results?resamples=200&seed=7")).json()
    two = (await client.get(f"/runs/{RUN_ID}/results?resamples=200&seed=7")).json()
    assert one == two


async def test_results_404(client):
    assert (await client.get("/runs/nope/results")).status_code == 404


async def test_perturbation_deltas_grid(client, seeded):
    resp = await client.get(f"/runs/{RUN_ID}/results/deltas?permutations=2000&seed=3")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    cells = body["cells"]
    # 2 configs x 2 dimensions x 1 condition
    assert set(cells) == {
        "cfgA:eva_a:noise",
        "cfgA:eva_x:noise",
        "cfgB:eva_a:noise",
        "cfgB:eva_x:noise",
    }
    # cfgA EVA-A: clean per-scenario rates {1, 2/3, 0} vs noise all 0
    # -> paired deltas [-1, -2/3, 0], mean -5/9
    hurt = cells["cfgA:eva_a:noise"]
    assert hurt["mean_delta"] == pytest.approx(-5 / 9)
    assert hurt["n_pairs"] == 3
    assert 0.0 < hurt["p_raw"] <= 1.0

    # no-effect cells: zero delta, p = 1, never significant
    for key in ("cfgB:eva_a:noise", "cfgA:eva_x:noise", "cfgB:eva_x:noise"):
        assert cells[key]["mean_delta"] == 0.0
        assert cells[key]["p_raw"] == 1.0
        assert cells[key]["significant"] is False
        # Holm never lowers p below raw
        assert cells[key]["p_adjusted"] >= cells[key]["p_raw"] - 1e-12
