"""End-to-end against the local compose stack (postgres + pubsub emulator).

Fan out 4 trials → publish → pull-consume with a stub trial runner that
copies the real live-trial-5 artifact bundle → run the *real* §8 gate with
fake judges → all 4 reach ``scored``; one scripted gate failure requeues
(republish through the real topic) and then scores on redelivery.

Marked ``integration`` (repo convention); skips cleanly when Docker or the
stack is unavailable. Every blocking call carries an explicit timeout.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from eval_gate import GateReport, run_gate
from eval_schemas import Run, Scenario, TrialState
from orchestrator import (
    Governor,
    TrialConsumer,
    TrialStore,
    init_db,
    plan_trials,
    publish_trials,
    run_health,
)
from orchestrator.db import metadata
from sqlalchemy.ext.asyncio import create_async_engine
from trial_worker.worker import TrialResult

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[3]
BUNDLE = REPO_ROOT / "artifacts" / "live-trial-5"
PROJECT = "account-pocs"
PG_URL = "postgresql+asyncpg://eval:eval@localhost:5432/eval"
EMULATOR = "localhost:8085"
STACK_TIMEOUT_S = 120


def _port_open(host: str, port: int, timeout: float = 2.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.fixture(scope="module")
def local_stack():
    """Bring up postgres+pubsub via docker compose; skip if unavailable."""
    if shutil.which("docker") is None:
        pytest.skip("docker not available")
    try:
        up = subprocess.run(
            ["docker", "compose", "up", "-d", "postgres", "pubsub"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=STACK_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        pytest.skip(f"docker compose up did not finish within {STACK_TIMEOUT_S}s")
    if up.returncode != 0:
        pytest.skip(f"docker compose up failed: {up.stderr[-500:]}")

    deadline = time.monotonic() + STACK_TIMEOUT_S
    while time.monotonic() < deadline:
        if _port_open("localhost", 5432) and _port_open("localhost", 8085):
            break
        time.sleep(2)
    else:
        subprocess.run(
            ["docker", "compose", "down"], cwd=REPO_ROOT, capture_output=True, timeout=60
        )
        pytest.skip(f"compose stack not healthy within {STACK_TIMEOUT_S}s")

    os.environ["PUBSUB_EMULATOR_HOST"] = EMULATOR
    yield
    os.environ.pop("PUBSUB_EMULATOR_HOST", None)
    subprocess.run(["docker", "compose", "down"], cwd=REPO_ROOT, capture_output=True, timeout=90)


@pytest.fixture(scope="module")
def pubsub_resources(local_stack):
    """Unique topic + pull subscription on the emulator; deleted after."""
    from google.cloud import pubsub_v1

    suffix = uuid.uuid4().hex[:8]
    topic_id = f"it-trials-{suffix}"
    sub_id = f"it-trials-worker-{suffix}"
    publisher = pubsub_v1.PublisherClient()
    subscriber = pubsub_v1.SubscriberClient()
    topic_path = publisher.topic_path(PROJECT, topic_id)
    sub_path = subscriber.subscription_path(PROJECT, sub_id)
    publisher.create_topic(request={"name": topic_path}, timeout=15)
    subscriber.create_subscription(
        request={"name": sub_path, "topic": topic_path, "ack_deadline_seconds": 60},
        timeout=15,
    )
    yield SimpleNamespace(
        publisher=publisher,
        subscriber=subscriber,
        topic_id=topic_id,
        topic_path=topic_path,
        sub_path=sub_path,
    )
    subscriber.delete_subscription(request={"subscription": sub_path}, timeout=15)
    publisher.delete_topic(request={"topic": topic_path}, timeout=15)
    subscriber.close()


# ---------------------------------------------------------------- stub legs


def stub_trial_runner(artifacts_root: Path):
    """Copy the real live-trial-5 bundle as this trial's artifacts."""

    async def run(msg: dict[str, Any]) -> TrialResult:
        dest = artifacts_root / msg["trial_id"]
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(BUNDLE, dest)
        result = json.loads((BUNDLE / "trial_result.json").read_text())
        return TrialResult(
            trial_id=msg["trial_id"],
            end_reason=result["end_reason"],
            task_completion=result["task_completion"],
            usage=result["usage"],
            artifacts={k: str(dest / Path(v).name) for k, v in result["artifacts"].items()},
            resumed=False,
            tool_validity=result["tool_validity"],
        )

    return run


class FakeBFJudge:
    def __init__(self) -> None:
        self.fail_once_for: set[str] = set()
        self._trial: str | None = None

    async def judge(self, **kwargs: Any) -> SimpleNamespace:
        flagged = self._trial in self.fail_once_for
        if flagged:
            self.fail_once_for.discard(self._trial)
        flags = {"decision_tree_violations": flagged}
        return SimpleNamespace(flags=flags, overall_valid=not flagged, rationale="fake")


class FakeUSFJudge:
    async def judge_turns(self, turns: list[Any]) -> SimpleNamespace:
        per_turn = [SimpleNamespace(rating=3, entity_issues=[], analysis="fake") for _ in turns]
        return SimpleNamespace(per_turn=per_turn, min_rating=3)


def make_gate_runner(artifacts_root: Path, scenario: Scenario, bf: FakeBFJudge):
    usf = FakeUSFJudge()

    async def gate(msg: dict[str, Any], result: TrialResult) -> GateReport:
        bf._trial = msg["trial_id"]
        return await run_gate(
            artifacts_root / msg["trial_id"], scenario, bf_judge=bf, usf_judge=usf
        )

    return gate


# ----------------------------------------------------------------------- test


async def test_end_to_end_local_stack(pubsub_resources, tmp_path):
    res = pubsub_resources
    run_id = f"it-{uuid.uuid4().hex[:8]}"
    run = Run(
        run_id=run_id,
        agent_config_ids=["cfgA"],
        scenario_set=["scn1", "scn2"],
        perturbations=[],
        k_clean=2,
    )
    scenario = Scenario(
        scenario_id="scn1",
        domain="airline",
        intent_type="single",
        user_goal="Change booking QF7HK2 to flight FL200.",
        persona_id="persona-default",
    )

    engine = create_async_engine(PG_URL)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(metadata.drop_all)
        await init_db(engine)
        store = TrialStore(engine)

        msgs = plan_trials(run)
        assert len(msgs) == 4
        await store.create_run(run, msgs)
        assert publish_trials(msgs, project=PROJECT, topic_id=res.topic_id) == 4

        bf = FakeBFJudge()
        flaky_trial = msgs[1]["trial_id"]
        bf.fail_once_for.add(flaky_trial)  # scripted gate failure -> requeue

        async def republish(msg: dict[str, Any]) -> None:
            publish_trials([msg], project=PROJECT, topic_id=res.topic_id)

        consumer = TrialConsumer(
            store,
            Governor({"live_sessions": 2, "gemini_qpm": 60, "tts_qps": 10}),
            trial_runner=stub_trial_runner(tmp_path),
            gate_runner=make_gate_runner(tmp_path, scenario, bf),
            republish=republish,
        )
        acked = await consumer.consume(
            res.sub_path,
            subscriber=res.subscriber,
            poll_timeout=5.0,
            idle_polls=3,
        )
        # 4 first deliveries + 1 redelivery of the requeued flaky trial.
        assert acked == 5

        for msg in msgs:
            row = await store.get_trial(msg["trial_id"])
            assert TrialState(row["state"]) == TrialState.SCORED, row
            assert row["gate"]["verdict"] == "score"
            # Real gate artifacts were produced per trial.
            assert (tmp_path / msg["trial_id"] / "gate_report.json").exists()

        flaky = await store.get_trial(flaky_trial)
        assert flaky["rerun_count"] == 1  # requeued once, then scored

        health = await run_health(store, run_id)
        assert health["states"]["scored"] == 4
        assert health["reruns"] == 1
        assert health["failed_infra"] == 0
    finally:
        await engine.dispose()
