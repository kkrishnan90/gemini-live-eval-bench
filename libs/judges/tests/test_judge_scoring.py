"""3-point mapping + EVA-A / EVA-X threshold gates (spec §9 table, §10)."""

from __future__ import annotations

import pytest
from eval_judges.scoring import (
    DEFAULT_THRESHOLDS,
    passes_eva_a,
    passes_eva_x,
    three_point_to_unit,
)


class TestThreePointMapping:
    @pytest.mark.parametrize(("rating", "expected"), [(1, 0.0), (2, 0.5), (3, 1.0)])
    def test_mapping(self, rating, expected):
        assert three_point_to_unit(rating) == expected

    @pytest.mark.parametrize("rating", [0, 4, -1, 3.5])
    def test_out_of_range(self, rating):
        with pytest.raises(ValueError):
            three_point_to_unit(rating)


GOOD_A = {"task_completion": 1.0, "faithfulness": 0.5, "speech_fidelity": 0.95}
GOOD_X = {"turn_taking": 0.8, "progression": 0.5, "conciseness": 0.5}


class TestGates:
    def test_thresholds_reexported_from_schemas(self):
        from eval_schemas import DEFAULT_THRESHOLDS as SOURCE

        assert DEFAULT_THRESHOLDS is SOURCE
        assert DEFAULT_THRESHOLDS["speech_fidelity"] == 0.95

    def test_eva_a_passes_at_thresholds(self):
        assert passes_eva_a(GOOD_A) is True

    @pytest.mark.parametrize(
        "override",
        [
            {"task_completion": 0.0},
            {"faithfulness": 0.49},
            {"speech_fidelity": 0.94},
        ],
    )
    def test_eva_a_single_metric_failure(self, override):
        assert passes_eva_a({**GOOD_A, **override}) is False

    def test_eva_x_passes_and_fails(self):
        assert passes_eva_x(GOOD_X) is True
        assert passes_eva_x({**GOOD_X, "turn_taking": 0.79}) is False

    def test_custom_thresholds(self):
        strict = {**DEFAULT_THRESHOLDS, "speech_fidelity": 0.99}
        assert passes_eva_a(GOOD_A, thresholds=strict) is False
        assert passes_eva_a({**GOOD_A, "speech_fidelity": 0.99}, thresholds=strict) is True

    def test_missing_metric_raises(self):
        with pytest.raises(KeyError):
            passes_eva_a({"task_completion": 1.0})
