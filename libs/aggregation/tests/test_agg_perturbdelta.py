"""Sign-flip permutation test + Holm-Bonferroni (9.3/9.6)."""

import random

import pytest
from eval_aggregation import holm_bonferroni, perturbation_deltas, sign_flip_test

# 10 scenarios, every delta -0.3: under sign-flipping, |mean| >= 0.3 only when
# ALL 10 flips agree in sign -> exact two-sided p = 2/2^10 ~= 0.00195.
OBVIOUS = [-0.3] * 10

# Mean ~ -0.008 against spread 0.3 -> comfortably null.
NULL = [0.3, -0.3, 0.31, -0.29, 0.28, -0.32, 0.3, -0.3, 0.27, -0.33]


def test_obvious_delta_small_p_and_null_large_p():
    p_obvious = sign_flip_test(OBVIOUS, n_permutations=10_000, rng=random.Random(0))
    assert p_obvious < 0.02  # exact value ~0.002

    p_null = sign_flip_test(NULL, n_permutations=10_000, rng=random.Random(0))
    assert p_null > 0.3

    # zero mean / empty deltas degenerate to p = 1
    assert sign_flip_test([0.1, -0.1], n_permutations=100, rng=random.Random(0)) == 1.0
    assert sign_flip_test([], n_permutations=100, rng=random.Random(0)) == 1.0


def test_permutation_p_deterministic_per_seed():
    p1 = sign_flip_test(NULL, n_permutations=2_000, rng=random.Random(5))
    p2 = sign_flip_test(NULL, n_permutations=2_000, rng=random.Random(5))
    assert p1 == p2


def test_holm_ordering_on_known_p_vector():
    # m=4, sorted p: d=.005 -> 4x = .02; a=.01 -> 3x = .03;
    # c=.03 -> 2x = .06; b=.04 -> 1x = .04, monotone max -> .06
    adjusted = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert adjusted == pytest.approx({"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})
    assert max(adjusted.values()) <= 1.0


def test_perturbation_deltas_grid_with_shared_baseline():
    clean = {f"s{i}": 1.0 for i in range(10)}
    hurt = {f"s{i}": 0.7 for i in range(10)}  # paired delta -0.3 everywhere
    same = dict(clean)  # no effect
    report = perturbation_deltas(
        clean, {"cfgA:eva_a:noise": hurt, "cfgA:eva_a:accent": same}, seed=0
    )
    noise = report.cells["cfgA:eva_a:noise"]
    accent = report.cells["cfgA:eva_a:accent"]
    assert noise.mean_delta == pytest.approx(-0.3)
    assert noise.significant and noise.p_adjusted <= 0.05
    assert accent.mean_delta == 0.0
    assert not accent.significant and accent.p_raw == 1.0
    assert noise.n_pairs == accent.n_pairs == 10
    # Holm never lowers a p-value
    assert noise.p_adjusted >= noise.p_raw


def test_perturbation_deltas_per_cell_baseline_and_scenario_pairing():
    clean = {
        "cfgA": {"s1": 1.0, "s2": 1.0, "s3": 1.0},
        "cfgB": {"s1": 0.5, "s2": 0.5},
    }
    perturbed = {
        "cfgA": {"s1": 0.0, "s2": 0.0, "sX": 0.9},  # sX unmatched -> dropped
        "cfgB": {"s1": 0.5, "s2": 0.5},
    }
    report = perturbation_deltas(clean, perturbed, seed=1)
    assert report.cells["cfgA"].n_pairs == 2
    assert report.cells["cfgA"].mean_delta == pytest.approx(-1.0)
    assert report.cells["cfgB"].mean_delta == 0.0
    with pytest.raises(KeyError):
        perturbation_deltas(clean, {"cfgC": {"s1": 1.0}}, seed=1)
