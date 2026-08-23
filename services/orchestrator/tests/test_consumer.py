"""Consumer paths: happy, rerun, cap→failed_infra, idempotency, crash reclaim,
duplicate-execution races (CAS losses) and serve-loop containment."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any

import pytest
from eval_evidence import evidence_instrument_identity, evidence_instrument_series_key
from eval_mocks.airline import scenario_simple_rebook
from eval_schemas import SimulatorConfig, TrialState
from orch_fixtures import (
    RecordingRepublisher,
    RecordingRunner,
    ScriptedGateRunner,
    make_trial_result,
)
from orchestrator import Governor, TrialConsumer, default_trial_runner
from orchestrator.consumer import execution_artifacts_dir, live_connection_weight
from orchestrator.db import IllegalTransition


@pytest.fixture
def governor() -> Governor:
    return Governor({"live_sessions": 4})


def make_consumer(store, governor, runner, gate, republisher) -> TrialConsumer:
    return TrialConsumer(
        store,
        governor,
        trial_runner=runner,
        gate_runner=gate,
        republish=republisher,
    )


def test_live_connection_weight_uses_resolved_backend():
    assert live_connection_weight({}) == 1
    assert live_connection_weight({"simulator_config": {"backend": "gemini_tts"}}) == 1
    assert live_connection_weight({"simulator_config": {"backend": "gemini_live_native"}}) == 2


async def test_consumer_separates_trial_and_live_connection_capacity(seeded_store):
    store, msgs = seeded_store
    msg = {
        **msgs[0],
        "simulator_config": {"backend": "gemini_live_native"},
    }
    governor = Governor({"trials": 1, "live_sessions": 2})
    base_runner = RecordingRunner()

    async def asserting_runner(payload):
        assert governor.headroom()["trials"]["in_use"] == 1
        assert governor.headroom()["live_sessions"]["in_use"] == 2
        return await base_runner(payload)

    consumer = TrialConsumer(
        store,
        governor,
        trial_runner=asserting_runner,
        gate_runner=ScriptedGateRunner(),
        republish=RecordingRepublisher(),
        governor_pool="trials",
        live_connection_pool="live_sessions",
    )
    assert await consumer.handle_message(msg) == "ack"
    assert governor.headroom()["trials"]["in_use"] == 0
    assert governor.headroom()["live_sessions"]["in_use"] == 0


async def test_happy_path_scored_and_acked(seeded_store, governor):
    store, msgs = seeded_store
    runner, gate, repub = RecordingRunner(), ScriptedGateRunner(), RecordingRepublisher()
    consumer = make_consumer(store, governor, runner, gate, repub)

    assert await consumer.handle_message(msgs[0]) == "ack"
    row = await store.get_trial(msgs[0]["trial_id"])
    assert TrialState(row["state"]) == TrialState.SCORED
    assert row["end_reason"] == "goal_resolved"
    assert row["gate"]["verdict"] == "score"
    assert repub.messages == []


async def test_rerun_path_requeues_then_scores(seeded_store, governor):
    store, msgs = seeded_store
    trial_id = msgs[0]["trial_id"]
    runner = RecordingRunner()
    gate = ScriptedGateRunner({trial_id: ["rerun", "score"]})  # flaky: fails once
    repub = RecordingRepublisher()
    consumer = make_consumer(store, governor, runner, gate, repub)

    assert await consumer.handle_message(msgs[0]) == "ack"
    row = await store.get_trial(trial_id)
    assert TrialState(row["state"]) == TrialState.QUEUED
    assert row["rerun_count"] == 1
    assert repub.messages == [msgs[0]]  # fresh trial, same spec

    # Redelivery of the republished message: gate now passes.
    assert await consumer.handle_message(repub.messages[0]) == "ack"
    row = await store.get_trial(trial_id)
    assert TrialState(row["state"]) == TrialState.SCORED
    assert row["rerun_count"] == 1
    assert runner.calls == [trial_id, trial_id]


async def test_rerun_cap_hits_failed_infra(seeded_store, governor):
    store, msgs = seeded_store
    trial_id = msgs[0]["trial_id"]
    gate = ScriptedGateRunner({trial_id: ["rerun"] * 10})  # never passes
    repub = RecordingRepublisher()
    consumer = make_consumer(store, governor, RecordingRunner(), gate, repub)

    for _ in range(4):  # initial attempt + 3 reruns
        assert await consumer.handle_message(msgs[0]) == "ack"
    row = await store.get_trial(trial_id)
    assert TrialState(row["state"]) == TrialState.FAILED_INFRA
    assert row["rerun_count"] == 3  # cap
    assert len(repub.messages) == 3  # no republish on the failed_infra attempt


async def test_condition_evidence_exhaustion_hits_existing_cap_without_relabeling(
    seeded_store, governor
):
    store, msgs = seeded_store
    trial_id = msgs[0]["trial_id"]

    async def exhausted_runner(msg):
        return make_trial_result(msg["trial_id"], "condition_evidence_exhausted")

    gate = ScriptedGateRunner({trial_id: ["rerun"] * 10})
    repub = RecordingRepublisher()
    consumer = make_consumer(store, governor, exhausted_runner, gate, repub)

    for _ in range(4):
        assert await consumer.handle_message(msgs[0]) == "ack"
    row = await store.get_trial(trial_id)
    assert TrialState(row["state"]) == TrialState.FAILED_INFRA
    assert row["rerun_count"] == 3
    assert row["end_reason"] == "condition_evidence_exhausted"
    assert row["end_reason"] != "user_abandoned"
    assert len(repub.messages) == 3


async def test_idempotent_redelivery_of_terminal_trial(seeded_store, governor):
    store, msgs = seeded_store
    runner, gate = RecordingRunner(), ScriptedGateRunner()
    consumer = make_consumer(store, governor, runner, gate, RecordingRepublisher())

    await consumer.handle_message(msgs[0])
    assert await consumer.handle_message(msgs[0]) == "ack"  # duplicate delivery
    assert runner.calls == [msgs[0]["trial_id"]]  # ran exactly once


async def test_unknown_trial_is_dropped(seeded_store, governor):
    store, _ = seeded_store
    runner = RecordingRunner()
    consumer = make_consumer(store, governor, runner, ScriptedGateRunner(), RecordingRepublisher())
    assert await consumer.handle_message({"trial_id": "ghost"}) == "ack"
    assert runner.calls == []


async def test_crash_nacks_and_redelivery_reclaims(seeded_store, governor):
    store, msgs = seeded_store
    trial_id = msgs[0]["trial_id"]
    runner = RecordingRunner(crashes={trial_id: 1})  # crashes on first attempt
    consumer = make_consumer(store, governor, runner, ScriptedGateRunner(), RecordingRepublisher())

    assert await consumer.handle_message(msgs[0]) == "nack"
    row = await store.get_trial(trial_id)
    assert TrialState(row["state"]) == TrialState.QUEUED  # honest retry state

    # Redelivery reclaims the running row and completes normally.
    assert await consumer.handle_message(msgs[0]) == "ack"
    row = await store.get_trial(trial_id)
    assert TrialState(row["state"]) == TrialState.SCORED
    assert runner.calls == [trial_id, trial_id]


async def test_fifth_delivery_failure_is_terminal_and_acked(seeded_store, governor):
    store, msgs = seeded_store
    msg = {**msgs[0], "_delivery_attempt": 5}
    trial_id = msg["trial_id"]
    runner = RecordingRunner(crashes={trial_id: 1})
    consumer = make_consumer(store, governor, runner, ScriptedGateRunner(), RecordingRepublisher())

    assert await consumer.handle_message(msg) == "ack"
    row = await store.get_trial(trial_id)
    assert TrialState(row["state"]) == TrialState.FAILED_INFRA
    assert row["end_reason"] == "delivery_attempts_exhausted"
    assert row["gate"]["stage"] == "execution"


async def test_lookup_failure_is_nonrecoverable_on_first_attempt(seeded_store, governor):
    store, msgs = seeded_store

    async def missing_config(_msg):
        raise LookupError("config missing")

    consumer = make_consumer(
        store, governor, missing_config, ScriptedGateRunner(), RecordingRepublisher()
    )
    assert await consumer.handle_message(msgs[0]) == "ack"
    row = await store.get_trial(msgs[0]["trial_id"])
    assert TrialState(row["state"]) == TrialState.FAILED_INFRA
    assert row["end_reason"] == "nonrecoverable_configuration"


async def test_evidence_failure_remains_visible_without_requeue_or_rerun(
    seeded_store, governor, tmp_path
):
    store, msgs = seeded_store
    config = SimulatorConfig(
        condition_evidence_mode="harness_evidence",
        evidence_contract_version="harness-evidence-v1",
    )
    snapshot = config.model_dump(mode="json")
    digest = hashlib.sha256(
        json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    msg = {
        **msgs[0],
        "simulator_config": snapshot,
        "simulator_config_hash": digest,
        "condition_evidence_instrument": evidence_instrument_identity(config)
        | {"series_key": evidence_instrument_series_key(digest, config)},
    }
    artifacts_root = tmp_path / "artifacts"
    runner = default_trial_runner(
        scenario_resolver=lambda _sid: scenario_simple_rebook(),
        config_resolver=lambda _cid: (_ for _ in ()).throw(
            AssertionError("config resolver called")
        ),
        toolset_factory=lambda _scenario: (_ for _ in ()).throw(AssertionError("toolset created")),
        artifacts_root=artifacts_root,
        live_client=object(),
        genai_client=object(),
    )
    republisher = RecordingRepublisher()
    consumer = make_consumer(
        store,
        governor,
        runner,
        ScriptedGateRunner(),
        republisher,
    )

    assert await consumer.handle_message(msg) == "ack"

    row = await store.get_trial(msg["trial_id"])
    assert TrialState(row["state"]) == TrialState.FAILED_INFRA
    assert row["end_reason"] == "nonrecoverable_configuration"
    assert row["rerun_count"] == 0
    assert "legacy_scenario_in_harness" in row["gate"]["detail"]
    assert republisher.messages == []
    assert not artifacts_root.exists()
    counters = await store.run_counters(msg["run_id"])
    assert counters["failed_infra"] == 1


# ------------------------------------------------- duplicate-execution races


class _StoreWrapper:
    """Delegates every store call to a real TrialStore (override to script)."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class CasLosingStore(_StoreWrapper):
    """Every ``transition`` loses the CAS to a concurrent execution that
    finalizes the row to ``failed_infra`` first (the incident's race)."""

    async def transition(self, trial_id: str, *_args: Any, **_fields: Any) -> None:
        try:
            await self.inner.transition(trial_id, TrialState.RUNNING, TrialState.FAILED_INFRA)
        except IllegalTransition:
            pass  # concurrent winner already ran; row is terminal either way
        raise IllegalTransition(f"{trial_id}: scripted CAS loss")


class RaisingTransitionStore(_StoreWrapper):
    """Every ``transition`` raises without moving the row (pure CAS miss)."""

    async def transition(self, trial_id: str, *_args: Any, **_fields: Any) -> None:
        raise IllegalTransition(f"{trial_id}: scripted CAS loss")


async def test_redelivery_of_midpipeline_trial_skips_execution(seeded_store, governor):
    """A duplicate delivery for a completed/validating row is ack+skip."""
    store, msgs = seeded_store
    trial_id = msgs[0]["trial_id"]
    assert await store.claim_trial(trial_id) is not None
    await store.transition(trial_id, TrialState.RUNNING, TrialState.COMPLETED)
    await store.transition(trial_id, TrialState.COMPLETED, TrialState.VALIDATING)

    runner = RecordingRunner()
    consumer = make_consumer(store, governor, runner, ScriptedGateRunner(), RecordingRepublisher())
    assert await consumer.handle_message(msgs[0]) == "ack"
    assert runner.calls == []  # never executed
    row = await store.get_trial(trial_id)
    assert TrialState(row["state"]) == TrialState.VALIDATING  # untouched


async def test_post_execution_failure_sets_honest_end_reason(seeded_store, governor):
    """Gate/score crash after a successful run is post_execution_failure —
    NOT delivery_attempts_exhausted (incident: attempt 2 of max 5)."""
    store, msgs = seeded_store
    msg = {**msgs[0], "_delivery_attempt": 2}

    async def crashing_gate(_msg, _result):
        raise RuntimeError("wave EOFError: truncated agent.wav")

    consumer = make_consumer(
        store, governor, RecordingRunner(), crashing_gate, RecordingRepublisher()
    )
    assert await consumer.handle_message(msg) == "ack"
    row = await store.get_trial(msg["trial_id"])
    assert TrialState(row["state"]) == TrialState.FAILED_INFRA
    assert row["end_reason"] == "post_execution_failure"
    assert "wave EOFError" in row["gate"]["detail"]


async def test_finalize_cas_loss_acks_obsolete_message(seeded_store, governor):
    """running→completed loses to a concurrent finalizer → ack, no raise."""
    store, msgs = seeded_store
    trial_id = msgs[0]["trial_id"]
    consumer = make_consumer(
        CasLosingStore(store),
        governor,
        RecordingRunner(),
        ScriptedGateRunner(),
        RecordingRepublisher(),
    )
    assert await consumer.handle_message(msgs[0]) == "ack"
    row = await store.get_trial(trial_id)
    assert TrialState(row["state"]) == TrialState.FAILED_INFRA  # winner's state


async def test_recovery_cas_loss_on_terminal_row_acks(seeded_store, governor):
    """Crash mid-run + running→queued recovery loses to a finalizer that made
    the row terminal → ack (obsolete message), exception contained."""
    store, msgs = seeded_store
    trial_id = msgs[0]["trial_id"]
    runner = RecordingRunner(crashes={trial_id: 1})
    consumer = make_consumer(
        CasLosingStore(store), governor, runner, ScriptedGateRunner(), RecordingRepublisher()
    )
    assert await consumer.handle_message(msgs[0]) == "ack"
    row = await store.get_trial(trial_id)
    assert TrialState(row["state"]) == TrialState.FAILED_INFRA


async def test_recovery_failure_on_live_row_nacks_contained(seeded_store, governor):
    """Recovery raises but the row is NOT terminal → nack for redelivery,
    and the exception never propagates out of handle_message."""
    store, msgs = seeded_store
    trial_id = msgs[0]["trial_id"]
    runner = RecordingRunner(crashes={trial_id: 1})
    consumer = make_consumer(
        RaisingTransitionStore(store),
        governor,
        runner,
        ScriptedGateRunner(),
        RecordingRepublisher(),
    )
    assert await consumer.handle_message(msgs[0]) == "nack"
    row = await store.get_trial(trial_id)
    assert TrialState(row["state"]) == TrialState.RUNNING  # claim stands; redelivery reclaims


# ---------------------------------------------------- serve-loop containment


class FakeSubscriber:
    """Scripted unary-pull subscriber: hands out batches, then empty pulls."""

    def __init__(self, batches: list[list[Any]]) -> None:
        self._batches = list(batches)
        self.acked: list[str] = []
        self.nacked: list[str] = []

    def pull(self, request: dict[str, Any], timeout: float) -> Any:
        batch = self._batches.pop(0) if self._batches else []
        return SimpleNamespace(received_messages=batch)

    def acknowledge(self, request: dict[str, Any]) -> None:
        self.acked.extend(request["ack_ids"])

    def modify_ack_deadline(self, request: dict[str, Any]) -> None:
        self.nacked.extend(request["ack_ids"])


def _received(payload: bytes, ack_id: str, delivery_attempt: int = 1) -> Any:
    return SimpleNamespace(
        message=SimpleNamespace(data=payload), ack_id=ack_id, delivery_attempt=delivery_attempt
    )


class ExplodingStore(_StoreWrapper):
    """get_trial raises — nothing in handle_message can even start."""

    async def get_trial(self, trial_id: str) -> Any:
        raise RuntimeError("db connection lost")


async def test_serve_loop_survives_per_message_failures(seeded_store, governor):
    """Poison payloads and handler exceptions are contained per message:
    consume() finishes the batch and keeps polling instead of crashing."""
    store, msgs = seeded_store
    good = json.dumps(msgs[0]).encode()
    poison = b"{not json"
    subscriber = FakeSubscriber([[_received(good, "ack-good"), _received(poison, "ack-poison")]])
    consumer = make_consumer(
        ExplodingStore(store),
        governor,
        RecordingRunner(),
        ScriptedGateRunner(),
        RecordingRepublisher(),
    )
    acked = await consumer.consume(
        "projects/p/subscriptions/s", subscriber=subscriber, poll_timeout=0.01, idle_polls=2
    )
    assert acked == 0
    assert subscriber.acked == []
    assert sorted(subscriber.nacked) == ["ack-good", "ack-poison"]  # both contained


async def test_serve_loop_acks_and_scores_alongside_a_cas_losing_trial(seeded_store, governor):
    """One message hitting IllegalTransition on BOTH transitions must not
    stop the batch: the healthy message in the same pull still scores."""
    store, msgs = seeded_store
    bad_store_row, good_row = msgs[0], msgs[1]
    # Poison the bad trial's transitions only: wrap transition per trial_id.
    inner_transition = store.transition

    async def selective_transition(trial_id, *args, **fields):
        if trial_id == bad_store_row["trial_id"]:
            raise IllegalTransition(f"{trial_id}: scripted CAS loss")
        return await inner_transition(trial_id, *args, **fields)

    wrapped = _StoreWrapper(store)
    wrapped.transition = selective_transition  # type: ignore[attr-defined]
    runner = RecordingRunner(crashes={bad_store_row["trial_id"]: 5})
    subscriber = FakeSubscriber(
        [
            [
                _received(json.dumps(bad_store_row).encode(), "ack-bad"),
                _received(json.dumps(good_row).encode(), "ack-good"),
            ]
        ]
    )
    consumer = make_consumer(
        wrapped, governor, runner, ScriptedGateRunner(), RecordingRepublisher()
    )
    acked = await consumer.consume(
        "projects/p/subscriptions/s", subscriber=subscriber, poll_timeout=0.01, idle_polls=2
    )
    assert acked == 1
    assert subscriber.acked == ["ack-good"]
    assert subscriber.nacked == ["ack-bad"]
    row = await store.get_trial(good_row["trial_id"])
    assert TrialState(row["state"]) == TrialState.SCORED


# ------------------------------------------------- artifact dir uniqueness


def test_execution_artifacts_dir_is_unique_per_execution(tmp_path):
    """Two executions of the SAME trial_id never share a scratch dir."""
    d1 = execution_artifacts_dir(tmp_path, "trial-1")
    d2 = execution_artifacts_dir(tmp_path, "trial-1")
    assert d1 != d2
    assert d1.parent == d2.parent == tmp_path
    assert d1.name.startswith("trial-1--") and d2.name.startswith("trial-1--")
