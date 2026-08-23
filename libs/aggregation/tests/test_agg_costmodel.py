"""Cost estimator + reconciliation (spec §15) — exact arithmetic."""

import pytest
from eval_aggregation import (
    CostEstimate,
    RateCard,
    estimate_run,
    per_simulator_live_tokens,
    per_trial_tokens,
    reconcile,
)

RATES = RateCard(
    live_input_usd_per_1m_tokens=3.00,
    live_output_usd_per_1m_tokens=12.00,
    sim_usd_per_minute=0.02,
    judge_usd_per_trial=0.10,
    system_instruction_tokens=2_000,
    turns_per_minute=4.0,
    agent_speaking_fraction=0.5,
)


def test_per_trial_token_model_triangular_growth():
    # 5 min: fresh = 25 tok/s x 300 s = 7500; n_turns = 20;
    # triangular factor = (20+1)/2 = 10.5
    # billed input = 7500 x 10.5 + 2000 x 20 = 78750 + 40000 = 118750
    # output = 7500 x 0.5 = 3750
    billed, output = per_trial_tokens(5.0, RATES)
    assert billed == pytest.approx(118_750)
    assert output == pytest.approx(3_750)


def test_estimate_run_exact():
    # 3 scenarios, k_clean=2, 1 perturbation x k_pert=1 -> 9 trials
    # expected = 9 x 1.15 = 10.35;  minutes = 10.35 x 5 = 51.75
    # live/trial = 118750/1e6*3 + 3750/1e6*12 = 0.35625 + 0.045 = 0.40125
    # live = 10.35 x 0.40125 = 4.1529375
    # sim  = 10.35 x 5 x 0.02 = 1.035
    # judge = 9 x 0.10 = 0.90 (judges only score gate-passing planned trials)
    est = estimate_run(3, 2, ["noise-10db"], 1, 5.0, RATES, expected_rerun_rate=0.15)
    assert est.trials == 9
    assert est.expected_trials == pytest.approx(10.35)
    assert est.total_minutes == pytest.approx(51.75)
    assert est.live_usd == pytest.approx(4.1529375)
    assert est.sim_usd == pytest.approx(1.035)
    assert est.judge_usd == pytest.approx(0.90)
    assert est.total_usd == pytest.approx(4.1529375 + 1.035 + 0.90)


def test_estimate_run_configs_and_int_perturbations():
    est = estimate_run(30, 5, 2, 3, 4.0, RATES, n_configs=2)
    assert est.trials == 2 * 30 * (5 + 2 * 3)  # 660


def test_live_native_simulator_prices_a_second_live_usage_curve():
    billed, output = per_simulator_live_tokens(5.0, RATES)
    assert billed == pytest.approx(79_375)
    assert output == pytest.approx(3_750)

    est = estimate_run(
        3,
        2,
        ["noise-10db"],
        1,
        5.0,
        RATES,
        expected_rerun_rate=0.15,
        simulator_backend="gemini_live_native",
    )
    simulator_per_trial = 79_375 / 1e6 * 3 + 3_750 / 1e6 * 12
    assert est.simulator_backend == "gemini_live_native"
    assert est.simulator_billed_input_tokens_per_trial == pytest.approx(79_375)
    assert est.simulator_output_tokens_per_trial == pytest.approx(3_750)
    assert est.sim_usd == pytest.approx(10.35 * simulator_per_trial)
    assert est.total_usd == pytest.approx(est.live_usd + est.sim_usd + est.judge_usd)


def test_estimate_rejects_unknown_simulator_backend():
    with pytest.raises(ValueError, match="unsupported simulator_backend"):
        estimate_run(1, 1, 0, 0, 1.0, RATES, simulator_backend="other")


def test_reconcile_sums_usage_rows_and_ignores_none():
    est = estimate_run(1, 1, 0, 0, 1.0, RATES, expected_rerun_rate=0.0)
    rows = [
        {"input_tokens": 1000, "output_tokens": 500, "cost_usd": 0.01},
        {"input_tokens": 2000, "output_tokens": 700, "cost_usd": 0.02},
        None,
    ]
    rec = reconcile(est, rows)
    assert rec.actual_trials == 2
    assert rec.actual_input_tokens == 3000
    assert rec.actual_output_tokens == 1200
    assert rec.actual_usd == pytest.approx(0.03)
    assert rec.delta_usd == pytest.approx(0.03 - est.total_usd)
    assert rec.ratio == pytest.approx(0.03 / est.total_usd)


def test_reconcile_zero_estimate_ratio_none():
    zero = CostEstimate(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert reconcile(zero, []).ratio is None


def test_reconcile_tagged_dual_leg_usage_without_double_counting():
    est = estimate_run(
        1,
        1,
        0,
        0,
        1.0,
        RATES,
        expected_rerun_rate=0.0,
        simulator_backend="gemini_live_native",
    )
    rows = [
        {
            "input_tokens": 999_999,  # parent summary must not be added again
            "output_tokens": 999_999,
            "legs": {
                "agent_under_test": {
                    "input_tokens": 1_000,
                    "output_tokens": 400,
                    "cost_usd": 0.01,
                },
                "user_simulator": {
                    "input_tokens": 800,
                    "output_tokens": 500,
                    "cost_usd": 0.02,
                },
            },
        }
    ]
    rec = reconcile(est, rows)
    assert rec.actual_input_tokens == 1_800
    assert rec.actual_output_tokens == 900
    assert rec.actual_agent_input_tokens == 1_000
    assert rec.actual_agent_output_tokens == 400
    assert rec.actual_simulator_input_tokens == 800
    assert rec.actual_simulator_output_tokens == 500
    assert rec.actual_usd == pytest.approx(0.03)
