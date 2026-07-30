"""Orchestrator test fixtures: sqlite-backed store, sample run, fake runners."""

from __future__ import annotations

from typing import Any

import pytest
from eval_gate import GateReport
from eval_schemas import Run
from orchestrator import TrialStore, init_db, plan_trials
from sqlalchemy.ext.asyncio import create_async_engine
from trial_worker.worker import TrialResult


@pytest.fixture
def sample_run() -> Run:
    # 2 configs x 3 scenarios x (k_clean=2 + 1 perturbation x k=1) = 18 trials
    return Run(
        run_id="run-1",
        agent_config_ids=["cfgA", "cfgB"],
        scenario_set=["scn1", "scn2", "scn3"],
        perturbations=["pert1"],
        k_clean=2,
        k_perturbed=1,
    )


@pytest.fixture
async def store(tmp_path) -> TrialStore:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/orch.db")
    await init_db(engine)
    yield TrialStore(engine)
    await engine.dispose()


@pytest.fixture
async def seeded_store(store, sample_run) -> tuple[TrialStore, list[dict[str, Any]]]:
    msgs = plan_trials(sample_run)
    await store.create_run(sample_run, msgs)
    return store, msgs


def make_trial_result(trial_id: str, end_reason: str = "goal_resolved") -> TrialResult:
    return TrialResult(
        trial_id=trial_id,
        end_reason=end_reason,
        task_completion=1,
        usage={"input_tokens": 10, "output_tokens": 5},
        artifacts={"user_wav": f"{trial_id}/user.wav"},
        resumed=False,
        tool_validity={"valid_ratio": 1.0},
    )


class ScriptedGateRunner:
    """Yields verdicts from a per-trial script; defaults to score."""

    def __init__(self, script: dict[str, list[str]] | None = None) -> None:
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.calls: list[str] = []

    async def __call__(self, msg: dict[str, Any], result: TrialResult) -> GateReport:
        trial_id = msg["trial_id"]
        self.calls.append(trial_id)
        verdicts = self.script.get(trial_id)
        verdict = verdicts.pop(0) if verdicts else "score"
        if verdict == "score":
            return GateReport(verdict="score", detail="all gates passed")
        return GateReport(verdict="rerun", stage=2, detail="scripted gate failure")


class RecordingRunner:
    """Fake trial runner that records calls; optional scripted crashes."""

    def __init__(self, crashes: dict[str, int] | None = None) -> None:
        self.calls: list[str] = []
        self.crashes = dict(crashes or {})  # trial_id -> remaining crashes

    async def __call__(self, msg: dict[str, Any]) -> TrialResult:
        trial_id = msg["trial_id"]
        self.calls.append(trial_id)
        if self.crashes.get(trial_id, 0) > 0:
            self.crashes[trial_id] -= 1
            raise RuntimeError("scripted worker crash")
        return make_trial_result(trial_id)


class RecordingRepublisher:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []

    async def __call__(self, msg: dict[str, Any]) -> None:
        self.messages.append(msg)
