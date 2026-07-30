"""pass@1/@k/^k formulas + cluster bootstrap (9.2/9.6), hand-computed grid."""

import pytest
from eval_aggregation import compute_pass_rates, passes_by_scenario

# The known grid: 3 scenarios x k=3.
#   S1 = [1,1,1]  S2 = [1,0,1]  S3 = [0,0,0]
# pass@1  = (3 + 2 + 0) / 9              = 5/9
# pass@k  = |{S1, S2}| / 3               = 2/3       (any-of-k per scenario)
# pass^3  = (1^3 + (2/3)^3 + 0^3) / 3    = (1 + 8/27)/3 = 35/81
# gap     = 2/3 - 35/81 = 54/81 - 35/81  = 19/81
GRID = {
    "S1": [True, True, True],
    "S2": [True, False, True],
    "S3": [False, False, False],
}


def test_exact_formulas_on_known_grid():
    r = compute_pass_rates(GRID, bootstrap_resamples=0)
    assert r.pass_at_1 == pytest.approx(5 / 9)
    assert r.pass_at_k == pytest.approx(2 / 3)
    assert r.pass_hat_k == pytest.approx(35 / 81)
    assert r.reliability_gap == pytest.approx(19 / 81)
    assert (r.n_scenarios, r.n_trials, r.k, r.ragged) == (3, 9, 3, False)


def test_ragged_k_uses_each_scenarios_own_k():
    # S2 lost a trial (k_2 = 2): pass@1 = 4/8, pass^k term = (1/2)^2
    ragged = {"S1": [True] * 3, "S2": [True, False], "S3": [False] * 3}
    r = compute_pass_rates(ragged, bootstrap_resamples=0)
    assert r.pass_at_1 == pytest.approx(4 / 8)
    assert r.pass_at_k == pytest.approx(2 / 3)
    assert r.pass_hat_k == pytest.approx((1.0 + 0.25 + 0.0) / 3)  # 5/12
    assert r.ragged is True


def test_failed_infra_excluded_before_computation():
    trials = [
        # S1: two scored passes + one failed_infra (excluded -> k_1 = 2)
        {"trial_id": "a", "scenario_id": "S1", "state": "scored", "scores": _scores(True)},
        {"trial_id": "b", "scenario_id": "S1", "state": "scored", "scores": _scores(True)},
        {"trial_id": "c", "scenario_id": "S1", "state": "failed_infra", "scores": None},
        # S2: one fail
        {"trial_id": "d", "scenario_id": "S2", "state": "scored", "scores": _scores(False)},
    ]
    grouped = passes_by_scenario(trials, "eva_a")
    assert grouped == {"S1": [True, True], "S2": [False]}


def test_bootstrap_ci_deterministic_per_seed_and_covers_point_estimate():
    a = compute_pass_rates(GRID, bootstrap_resamples=2_000, seed=42)
    b = compute_pass_rates(GRID, bootstrap_resamples=2_000, seed=42)
    assert a.ci == b.ci  # same seed -> byte-identical CIs

    # different seed -> different resamples (needs enough scenarios that the
    # percentile bounds are not pinned at the 0/1 extremes, unlike GRID's 3)
    big = {f"s{i}": [j < (i % 4) for j in range(3)] for i in range(12)}
    c1 = compute_pass_rates(big, bootstrap_resamples=2_000, seed=7)
    c2 = compute_pass_rates(big, bootstrap_resamples=2_000, seed=8)
    assert c1.ci != c2.ci

    # coverage sanity: every 95% CI contains its point estimate
    point = {
        "pass@1": a.pass_at_1,
        "pass@k": a.pass_at_k,
        "pass^k": a.pass_hat_k,
        "gap": a.reliability_gap,
    }
    for stat, (lo, hi) in a.ci.items():
        assert lo <= point[stat] <= hi, stat
        assert 0.0 <= lo <= hi <= 1.0


def test_empty_input_rejected():
    with pytest.raises(ValueError):
        compute_pass_rates({}, bootstrap_resamples=0)


def _scores(passing: bool) -> dict[str, float]:
    return {
        "task_completion": 1.0 if passing else 0.0,
        "faithfulness": 1.0,
        "speech_fidelity": 1.0,
        "turn_taking": 1.0,
        "progression": 1.0,
        "conciseness": 1.0,
    }
