"""Calibration harness: hand-verified kappa/spearman + end-to-end (6.6/6.7)."""

from __future__ import annotations

import json
import math
import random
from types import SimpleNamespace

import pytest
from eval_judges.calibration import (
    CalibrationItem,
    CalibrationSet,
    agreement_matrix,
    quadratic_weighted_kappa,
    run_calibration,
    spearman_rho,
    stochasticity_probe,
)


class TestQuadraticWeightedKappa:
    def test_perfect_agreement(self):
        assert quadratic_weighted_kappa([1, 2, 3, 1, 2, 3], [1, 2, 3, 1, 2, 3]) == 1.0

    def test_hand_verified_3x3(self):
        # human = [1,2,3,1,2,3], judge = [1,2,3,1,2,2]; n=6, K=3.
        # Observed confusion (rows=human, cols=judge):
        #   O = [[2,0,0],
        #        [0,2,0],
        #        [0,1,1]]
        # Marginals: rows (2,2,2), cols (2,3,1).
        # Weights w_ij = (i-j)^2 / (K-1)^2 = (i-j)^2/4:
        #   same cat 0, one apart 0.25, two apart 1.0.
        # Numerator  Sum w*O = 0.25 * O[3][2] = 0.25.
        # Expected E_ij = row_i*col_j/6; denominator Sum w*E:
        #   w12*E12 = .25 * (2*3/6=1)    = 0.25
        #   w13*E13 = 1   * (2*1/6=1/3)  = 1/3
        #   w21*E21 = .25 * (2*2/6=2/3)  = 1/6
        #   w23*E23 = .25 * (2*1/6=1/3)  = 1/12
        #   w31*E31 = 1   * (2*2/6=2/3)  = 2/3
        #   w32*E32 = .25 * (2*3/6=1)    = 0.25
        #   total = 1.75
        # kappa = 1 - 0.25/1.75 = 1 - 1/7 = 6/7.
        kappa = quadratic_weighted_kappa([1, 2, 3, 1, 2, 3], [1, 2, 3, 1, 2, 2])
        assert kappa == pytest.approx(6 / 7)

    def test_binary_labels(self):
        # human = [0,0,1,1], judge = [0,1,1,1].
        # O = [[1,1],[0,2]]; rows (2,2), cols (1,3); w = [[0,1],[1,0]].
        # num = 1*O[0][1] = 1; den = 1*E01 + 1*E10 = (2*3/4) + (2*1/4) = 2.
        # kappa = 1 - 1/2 = 0.5.
        assert quadratic_weighted_kappa([0, 0, 1, 1], [0, 1, 1, 1]) == pytest.approx(0.5)

    def test_random_judge_kappa_near_zero(self):
        rng = random.Random(42)
        human = [(i % 3) + 1 for i in range(300)]
        judge = [rng.choice([1, 2, 3]) for _ in range(300)]
        assert abs(quadratic_weighted_kappa(human, judge)) < 0.15

    def test_systematic_disagreement_negative(self):
        # Judge always maximally wrong: 1<->3.
        kappa = quadratic_weighted_kappa([1, 2, 3, 1, 2, 3], [3, 2, 1, 3, 2, 1])
        assert kappa < 0

    def test_degenerate_single_category(self):
        assert quadratic_weighted_kappa([2, 2], [2, 2]) == 1.0

    def test_explicit_labels_widen_categories(self):
        # Same data, but declare label 3 exists even though unobserved.
        k = quadratic_weighted_kappa([1, 2, 1, 2], [1, 2, 1, 2], labels=[1, 2, 3])
        assert k == 1.0

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            quadratic_weighted_kappa([1], [1, 2])


class TestSpearman:
    def test_perfect_positive(self):
        assert spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)

    def test_perfect_negative(self):
        assert spearman_rho([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)

    def test_known_ranking(self):
        # a = [1,2,3,4,5], b = [1,3,2,5,4]: ranks equal values.
        # cov of centered ranks = 4+0+0+2+2 = 8; var = 10 each -> rho = 0.8.
        assert spearman_rho([1, 2, 3, 4, 5], [1, 3, 2, 5, 4]) == pytest.approx(0.8)

    def test_ties_average_ranks(self):
        # b has a tie: [1,2,2,4] -> ranks [1, 2.5, 2.5, 4].
        rho = spearman_rho([1, 2, 3, 4], [1, 2, 2, 4])
        # cov = (-1.5)(-1.5)+(-0.5)(0)+(0.5)(0)+(1.5)(1.5) = 4.5
        # var_a = 5; var_b = 2.25+0+0+2.25 = 4.5 -> rho = 4.5/sqrt(22.5)
        assert rho == pytest.approx(4.5 / math.sqrt(5 * 4.5))

    def test_constant_side_is_nan(self):
        assert math.isnan(spearman_rho([1, 1, 1], [1, 2, 3]))


class TestAgreementMatrix:
    def test_matrix(self):
        cats, matrix = agreement_matrix([1, 2, 3, 3], [1, 2, 2, 3])
        assert cats == [1, 2, 3]
        assert matrix == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]


class _ScriptedJudge:
    """Async judge whose verdicts come from a script keyed by input."""

    def __init__(self, fn, name="scripted"):
        self._fn = fn
        self.spec = SimpleNamespace(name=name, model_id="fake-model", prompt_hash="deadbeef")

    async def judge(self, **inputs):
        return {"rating": self._fn(inputs)}


def _calset(labels: list[int]) -> CalibrationSet:
    items = [
        CalibrationItem(
            id=f"item-{i}",
            inputs={"expected": label},
            human_label=label,
            planted=(label == 1),
            corruption="fabricated_fee" if label == 1 else None,
        )
        for i, label in enumerate(labels)
    ]
    return CalibrationSet(items=items)


class TestRunCalibration:
    async def test_judge_equals_labels_kappa_one(self):
        calset = _calset([1, 2, 3, 1, 2, 3, 3, 2])
        judge = _ScriptedJudge(lambda inputs: inputs["expected"])
        report = await run_calibration(judge, calset)
        assert report.kappa == pytest.approx(1.0)
        assert report.rho == pytest.approx(1.0)
        assert report.rho_kappa_divergence == pytest.approx(0.0)
        assert report.bias_ok is True
        assert report.n == 8
        assert report.judge_name == "scripted"
        assert report.prompt_hash == "deadbeef"

    async def test_random_judge_kappa_near_zero(self):
        rng = random.Random(7)
        calset = _calset([((i % 3) + 1) for i in range(240)])
        judge = _ScriptedJudge(lambda inputs: rng.choice([1, 2, 3]))
        report = await run_calibration(judge, calset)
        assert abs(report.kappa) < 0.15

    async def test_report_markdown(self):
        calset = _calset([1, 2, 3, 2])
        judge = _ScriptedJudge(lambda inputs: max(1, inputs["expected"] - 0))
        report = await run_calibration(judge, calset)
        md = report.to_markdown()
        assert "quadratic-weighted kappa" in md
        assert "fake-model" in md and "deadbeef" in md
        assert "Agreement matrix" in md

    async def test_disagreements_listed_with_planted_flag(self):
        calset = _calset([1, 3])
        judge = _ScriptedJudge(lambda inputs: 3)  # misses the planted corruption
        report = await run_calibration(judge, calset)
        md = report.to_markdown()
        assert "item-0" in md and "planted=fabricated_fee" in md

    async def test_wrapper_style_outputs_supported(self):
        class _AttrJudge:
            spec = SimpleNamespace(name="attr", model_id="m", prompt_hash="h")

            async def judge(self, **inputs):
                return SimpleNamespace(rating=inputs["expected"], parsed=None)

        report = await run_calibration(_AttrJudge(), _calset([1, 2, 3]))
        assert report.kappa == pytest.approx(1.0)


class TestCalibrationSetLoader:
    def test_load_jsonl(self, tmp_path):
        path = tmp_path / "calset.jsonl"
        rows = [
            {"id": "a", "inputs": {"trace": "t1"}, "human_label": 3},
            {
                "id": "b",
                "inputs": {"trace": "t2"},
                "human_label": 1,
                "planted": True,
                "corruption": "substitution",
            },
        ]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
        calset = CalibrationSet.load_jsonl(path)
        assert len(calset) == 2
        assert calset.items[0].planted is False
        assert calset.items[1].corruption == "substitution"
        assert calset.items[1].human_label == 1.0

    def test_bad_json_raises_with_line_number(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"id": "a"\n', encoding="utf-8")
        with pytest.raises(ValueError, match="bad.jsonl:1"):
            CalibrationSet.load_jsonl(path)


class TestStochasticityProbe:
    async def test_deterministic_judge_zero_variance(self):
        judge = _ScriptedJudge(lambda inputs: inputs["expected"])
        items = _calset([2, 3]).items
        report = await stochasticity_probe(judge, items, n=3)
        assert report.mean_variance == 0.0
        assert report.per_item["item-0"]["scores"] == [2.0, 2.0, 2.0]

    async def test_noisy_judge_variance(self):
        scores = iter([1, 2, 3])
        judge = _ScriptedJudge(lambda inputs: next(scores))
        items = _calset([2]).items
        report = await stochasticity_probe(judge, items, n=3)
        # mean 2, population variance ((1-2)^2 + 0 + (3-2)^2)/3 = 2/3.
        assert report.per_item["item-0"]["variance"] == pytest.approx(2 / 3)
        assert "stochasticity" in report.to_markdown()
