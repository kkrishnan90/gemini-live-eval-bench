"""ThresholdSet + recompute (9.1): overrides, dimension gating, immutability."""

import copy

import pytest
from eval_aggregation import ThresholdSet, recompute
from eval_schemas import DEFAULT_THRESHOLDS

PASSING = {
    "task_completion": 1.0,
    "faithfulness": 0.8,
    "speech_fidelity": 1.0,
    "turn_taking": 0.9,
    "progression": 1.0,
    "conciseness": 0.5,
}


def test_default_matches_schema_defaults():
    assert dict(ThresholdSet.default().values) == DEFAULT_THRESHOLDS


def test_apply_per_metric_booleans():
    tset = ThresholdSet.default()
    scores = dict(PASSING, faithfulness=0.4)  # 0.4 < 0.5 default tau
    result = tset.apply(scores)
    assert result["faithfulness"] is False
    assert all(result[m] for m in result if m != "faithfulness")


def test_apply_skips_absent_and_none_scores():
    result = ThresholdSet.default().apply({"task_completion": 1.0, "faithfulness": None})
    assert result == {"task_completion": True}


def test_overrides_change_gating_and_reject_unknown_metric():
    healthcare = ThresholdSet.with_overrides({"speech_fidelity": 0.99})
    scores = dict(PASSING, speech_fidelity=0.97)
    assert ThresholdSet.default().passes_eva_a(scores) is True
    assert healthcare.passes_eva_a(scores) is False
    with pytest.raises(KeyError):
        ThresholdSet.with_overrides({"vibes": 0.5})


def test_dimension_passes_uses_judges_scoring():
    dims = ThresholdSet.default().dimension_passes(dict(PASSING, turn_taking=0.5))
    assert dims["eva_a"] is True
    assert dims["eva_x"] is False


def test_recompute_is_pure_over_immutable_raw_scores():
    """Raw scores are immutable (§10): recompute never mutates its inputs."""
    trials = [
        {"trial_id": "t1", "scenario_id": "s1", "scores": dict(PASSING)},
        {"trial_id": "t2", "scenario_id": "s1", "scores": dict(PASSING, faithfulness=0.4)},
        {"trial_id": "t3", "scenario_id": "s2", "scores": None},  # unscored
    ]
    frozen = copy.deepcopy(trials)

    default = recompute(trials)
    assert [r["eva_a"] for r in default] == [True, False, None]

    lenient = recompute(trials, {"faithfulness": 0.3})
    assert [r["eva_a"] for r in lenient] == [True, True, None]

    # the raw inputs — including every nested score dict — are untouched
    assert trials == frozen
    assert trials[1]["scores"]["faithfulness"] == 0.4


def test_recompute_partial_scores_yield_none_dimension():
    rows = recompute([{"trial_id": "t", "scenario_id": "s", "scores": {"task_completion": 1.0}}])
    assert rows[0]["eva_a"] is None
    assert rows[0]["metrics"] == {"task_completion": True}
