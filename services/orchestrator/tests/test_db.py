"""§5.2 state machine enforcement: legal edges, illegal edges, CAS, claims."""

from __future__ import annotations

import itertools

import pytest
import sqlalchemy as sa
from eval_schemas import TrialState
from orchestrator import LEGAL_TRANSITIONS, IllegalTransition, run_health
from orchestrator.db import trials

ALL_STATES = list(TrialState)


async def _force_state(store, trial_id: str, state: TrialState) -> None:
    async with store._session() as session, session.begin():
        await session.execute(
            sa.update(trials).where(trials.c.trial_id == trial_id).values(state=state)
        )


async def test_create_run_fans_out_rows(seeded_store):
    store, msgs = seeded_store
    assert len(msgs) == 18
    counters = await store.run_counters("run-1")
    assert counters["trials"] == 18
    assert counters["states"]["queued"] == 18


@pytest.mark.parametrize("edge", sorted(LEGAL_TRANSITIONS))
async def test_legal_transitions(seeded_store, edge):
    store, msgs = seeded_store
    trial_id = msgs[0]["trial_id"]
    from_state, to_state = edge
    await _force_state(store, trial_id, from_state)
    await store.transition(trial_id, from_state, to_state)
    row = await store.get_trial(trial_id)
    assert TrialState(row["state"]) == to_state


@pytest.mark.parametrize(
    "edge",
    sorted(
        (a, b)
        for a, b in itertools.product(ALL_STATES, ALL_STATES)
        if (a, b) not in LEGAL_TRANSITIONS
    ),
)
async def test_illegal_transitions_raise(seeded_store, edge):
    store, msgs = seeded_store
    trial_id = msgs[0]["trial_id"]
    from_state, to_state = edge
    await _force_state(store, trial_id, from_state)
    with pytest.raises(IllegalTransition):
        await store.transition(trial_id, from_state, to_state)
    row = await store.get_trial(trial_id)
    assert TrialState(row["state"]) == from_state  # unchanged


async def test_cas_miss_raises_with_actual_state(seeded_store):
    store, msgs = seeded_store
    trial_id = msgs[0]["trial_id"]  # row is queued
    with pytest.raises(IllegalTransition, match="queued"):
        await store.transition(trial_id, TrialState.RUNNING, TrialState.COMPLETED)


async def test_claim_paths(seeded_store):
    store, msgs = seeded_store
    trial_id = msgs[0]["trial_id"]
    assert await store.claim_trial(trial_id) == TrialState.QUEUED
    # Reclaim of a running trial (crash redelivery) is allowed.
    assert await store.claim_trial(trial_id) == TrialState.RUNNING
    # Terminal / mid-pipeline rows are not claimable.
    await _force_state(store, trial_id, TrialState.SCORED)
    assert await store.claim_trial(trial_id) is None
    await _force_state(store, trial_id, TrialState.VALIDATING)
    assert await store.claim_trial(trial_id) is None
    assert await store.claim_trial("no-such-trial") is None


async def test_transition_stores_fields_and_counters(seeded_store):
    store, msgs = seeded_store
    a, b = msgs[0]["trial_id"], msgs[1]["trial_id"]
    await store.claim_trial(a)
    await store.transition(a, TrialState.RUNNING, TrialState.COMPLETED, end_reason="goal_resolved")
    await store.transition(a, TrialState.COMPLETED, TrialState.VALIDATING)
    await store.transition(
        a, TrialState.VALIDATING, TrialState.QUEUED, rerun_count=1, gate={"verdict": "rerun"}
    )
    row = await store.get_trial(a)
    assert row["rerun_count"] == 1
    assert row["gate"] == {"verdict": "rerun"}
    assert row["end_reason"] == "goal_resolved"

    await _force_state(store, b, TrialState.FAILED_INFRA)
    health = await run_health(store, "run-1")
    assert health["states"]["failed_infra"] == 1
    assert health["reruns"] == 1
    assert health["rerun_rate"] == pytest.approx(1 / 18)
    assert health["dlq_depth"] is None
