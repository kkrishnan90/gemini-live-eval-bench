"""G3 smoke/regression: variance_decomposition decompose() + recommended_k."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[3]

spec = importlib.util.spec_from_file_location(
    "variance_decomposition", ROOT / "scripts" / "variance_decomposition.py"
)
assert spec is not None and spec.loader is not None
vd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vd)

# Balanced design: 2 configs x 2 scenarios x k=2 trials per cell.
BALANCED_ROWS = [
    {"run_id": "r1", "config_id": "flash", "scenario_id": "billing", "score": 0.8},
    {"run_id": "r2", "config_id": "flash", "scenario_id": "billing", "score": 0.75},
    {"run_id": "r1", "config_id": "flash", "scenario_id": "noise", "score": 0.4},
    {"run_id": "r2", "config_id": "flash", "scenario_id": "noise", "score": 0.5},
    {"run_id": "r1", "config_id": "pro", "scenario_id": "billing", "score": 0.85},
    {"run_id": "r2", "config_id": "pro", "scenario_id": "billing", "score": 0.9},
    {"run_id": "r1", "config_id": "pro", "scenario_id": "noise", "score": 0.35},
    {"run_id": "r2", "config_id": "pro", "scenario_id": "noise", "score": 0.3},
]


class TestDecompose:
    def test_balanced_design_reduces_to_paper_formulas(self):
        # Hand-computed expected mean squares for this exact fixture:
        # MS_int = 0.0253125, MS_E = 0.0021875 -> sigma2_int = (MS_int-MS_E)/k.
        result = vd.decompose(BALANCED_ROWS)
        var = result["variance"]
        assert var["residual"] == 0.0021875
        assert abs(var["model_x_scenario"] - (0.0253125 - 0.0021875) / 2) < 1e-12
        # Scenario: (MS_scn - MS_int)/(k*I); config main effect clamps to 0.
        assert abs(var["scenario"] - 0.089375) < 1e-12
        assert var["config"] == 0.0

    def test_shares_sum_to_one(self):
        shares = vd.decompose(BALANCED_ROWS)["shares"]
        assert abs(sum(shares.values()) - 1.0) < 1e-9


class TestRecommendedK:
    def test_infeasible_when_scenario_variance_dominates(self):
        result = vd.decompose(BALANCED_ROWS)
        k, j_floor = vd.recommended_k(result, target_ci_width=0.05, confidence=0.95)
        assert k is None
        assert j_floor == 138  # ceil(sigma2_scn * z^2 / h^2), hand-computed

    def test_feasible_small_k_for_low_noise_data(self):
        # Near-additive, low-variance scores: tiny scenario effect, no
        # interaction/residual -> k = 1 already meets a ±0.05 CI.
        rows = [
            {"config_id": c, "scenario_id": s, "score": v, "run_id": f"r{i}"}
            for i in range(2)
            for c in ("flash", "pro")
            for s, v in (("billing", 0.50), ("noise", 0.52))
        ]
        result = vd.decompose(rows)
        k, _ = vd.recommended_k(result, target_ci_width=0.05, confidence=0.95)
        assert k == 1
