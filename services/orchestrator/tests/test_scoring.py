"""Complete scorer integration over a frozen artifact bundle with fake judges."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from eval_judges.judges import FaithfulnessViolation
from eval_mocks.airline import scenario_simple_rebook
from eval_schemas import AgentConfig
from orchestrator.scoring import default_score_runner
from trial_worker.worker import TrialResult

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
BUNDLE = REPO_ROOT / "artifacts" / "live-trial-5"
pytestmark = pytest.mark.skipif(not BUNDLE.exists(), reason="live-trial-5 bundle not present")


class FakeJudge:
    def __init__(self, *, rating: int = 3, score: float = 1.0, violations=()) -> None:
        self.rating = rating
        self.score = score
        self.violations = list(violations)
        self.calls: list[dict] = []

    async def judge(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            rating=self.rating,
            score=self.score,
            violations=self.violations,
            rationale="auditable fake rationale",
            result=SimpleNamespace(
                model_id="gemini-3.5-flash",
                prompt_hash="a" * 64,
                usage={"total_token_count": 10},
            ),
        )


async def test_default_score_runner_populates_all_thresholded_metrics(tmp_path):
    trial_id = "score-test"
    directory = tmp_path / trial_id
    shutil.copytree(REPO_ROOT / "artifacts" / "live-trial-5", directory)
    scenario = scenario_simple_rebook()
    config = AgentConfig(config_id="cfg", system_instruction="Follow tool results.")
    result = TrialResult(
        trial_id=trial_id,
        end_reason="goal_resolved",
        task_completion=1,
        usage={},
        artifacts={
            "agent_wav": str(directory / "agent.wav"),
            "user_wav": str(directory / "user.wav"),
            "bus_events": str(directory / "bus_events.jsonl"),
            "audit_log": str(directory / "audit_log.jsonl"),
        },
        resumed=False,
        tool_validity={"counts": {"valid": 6}, "total": 6},
    )
    faithfulness_judge = FakeJudge(
        rating=2,
        violations=[
            FaithfulnessViolation(
                turn=3,
                quote="I have already waived the fee",
                ground="none",
                severity="minor",
            )
        ],
    )
    scorer = default_score_runner(
        scenario_resolver=lambda _sid: scenario,
        config_resolver=lambda _cid: config,
        faithfulness_judge=faithfulness_judge,
        speech_fidelity_judge=FakeJudge(score=0.97),
        progression_judge=FakeJudge(rating=3),
        conciseness_judge=FakeJudge(rating=2),
        artifacts_root=tmp_path,
    )
    scores = await scorer(
        {"trial_id": trial_id, "scenario_id": scenario.scenario_id, "agent_config_id": "cfg"},
        result,
    )

    assert set(scores) == {
        "task_completion",
        "faithfulness",
        "speech_fidelity",
        "turn_taking",
        "progression",
        "conciseness",
        "tonality",
        "fcsr",
        "instruction_following",
        "adversarial_robustness",
        "context_retention",
        "diagnostics",
        "rationales",
    }
    assert scores["faithfulness"] == 0.5
    assert scores["speech_fidelity"] == 0.97
    assert scores["progression"] == 1.0
    assert scores["conciseness"] == 0.5
    assert (directory / "scores.json").is_file()

    # The faithfulness judge sees agent-visible policy only: no harness
    # ground truth (expected_tool_calls) it could cite as "policy".
    [call] = faithfulness_judge.calls
    policies = json.loads(call["policies"])
    assert set(policies) == {"auth_requirements"}
    assert policies["auth_requirements"] == scenario.auth_requirements
    assert "expected_tool_calls" not in call["policies"]

    # Raw verdict (1-3 rating + violations) persisted for drill-down audit.
    payload = json.loads((directory / "scores.json").read_text(encoding="utf-8"))
    faithfulness_audit = payload["judges"]["faithfulness"]
    assert faithfulness_audit["rating"] == 2
    assert faithfulness_audit["violations"] == [
        {
            "turn": 3,
            "quote": "I have already waived the fee",
            "ground": "none",
            "severity": "minor",
        }
    ]
    # Existing audit triple untouched.
    assert faithfulness_audit["model"] == "gemini-3.5-flash"
    assert faithfulness_audit["prompt_hash"] == "a" * 64
    # Other judges keep the plain audit shape (no rating/violations bleed).
    assert set(payload["judges"]["progression"]) == {"model", "prompt_hash", "usage"}
