"""Persistence for runs/trials + the §5.2 state machine, enforced in SQL.

Plain SQLAlchemy Core (async) — Alembic is deliberately deferred; Phase 7
bootstraps with ``metadata.create_all``. JSON columns are JSONB on Postgres
and generic JSON elsewhere (unit tests run on aiosqlite).

State machine (persisted states are the six ``eval_schemas.TrialState``
values; Provisioning/Recovering/Scoring are worker/pipeline-internal):

    queued → running            worker claims trial (FOR UPDATE SKIP LOCKED)
    running → completed         trial finished, artifacts frozen
    running → queued            crash reclaim (nack redelivery resets claim)
    completed → validating      gate starts
    validating → scored         all gates passed, metrics recorded
    validating → queued         gate failed, rerun_count < cap (regenerate)
    validating → failed_infra   rerun cap hit

Every ``transition`` is a compare-and-swap: ``UPDATE … WHERE state =
from_state``. An illegal edge raises before touching the DB; a legal edge
that loses the race (row no longer in ``from_state``) raises
:class:`IllegalTransition` with the observed state.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
from eval_schemas import Run, TrialState
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

__all__ = [
    "LEGAL_TRANSITIONS",
    "TERMINAL_STATES",
    "IllegalTransition",
    "TrialStore",
    "init_db",
    "metadata",
    "runs",
    "trials",
]

JSONVariant = sa.JSON().with_variant(JSONB(), "postgresql")

metadata = sa.MetaData()

runs = sa.Table(
    "runs",
    metadata,
    sa.Column("run_id", sa.String, primary_key=True),
    sa.Column("payload", JSONVariant, nullable=False),  # full eval_schemas.Run dump
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
)

trials = sa.Table(
    "trials",
    metadata,
    sa.Column("trial_id", sa.String, primary_key=True),
    sa.Column("run_id", sa.String, sa.ForeignKey("runs.run_id"), nullable=False, index=True),
    sa.Column("scenario_id", sa.String, nullable=False),
    sa.Column("agent_config_id", sa.String, nullable=False),
    sa.Column("perturbation_id", sa.String, nullable=True),  # NULL == clean
    sa.Column("trial_index", sa.Integer, nullable=False, default=0),
    sa.Column(
        "state",
        sa.Enum(TrialState, name="trial_state", values_callable=lambda e: [m.value for m in e]),
        nullable=False,
        default=TrialState.QUEUED,
        index=True,
    ),
    sa.Column("rerun_count", sa.Integer, nullable=False, default=0),
    sa.Column("end_reason", sa.String, nullable=True),
    sa.Column("resumed", sa.Boolean, nullable=False, default=False),
    sa.Column("artifacts", JSONVariant, nullable=True),
    sa.Column("usage", JSONVariant, nullable=True),
    sa.Column("gate", JSONVariant, nullable=True),  # gate_report.json payload
    sa.Column("scores", JSONVariant, nullable=True),
    sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
)

TERMINAL_STATES = frozenset({TrialState.SCORED, TrialState.FAILED_INFRA})

LEGAL_TRANSITIONS: frozenset[tuple[TrialState, TrialState]] = frozenset(
    {
        (TrialState.QUEUED, TrialState.RUNNING),
        (TrialState.RUNNING, TrialState.COMPLETED),
        (TrialState.RUNNING, TrialState.QUEUED),  # crash reclaim on redelivery
        (TrialState.RUNNING, TrialState.FAILED_INFRA),  # execution retries exhausted
        (TrialState.COMPLETED, TrialState.VALIDATING),
        (TrialState.VALIDATING, TrialState.SCORED),
        (TrialState.VALIDATING, TrialState.QUEUED),  # regeneration (§8)
        (TrialState.VALIDATING, TrialState.FAILED_INFRA),  # rerun cap hit
    }
)


class IllegalTransition(RuntimeError):
    """Raised for an edge outside §5.2, or a CAS that lost to another writer."""


def _now() -> datetime:
    return datetime.now(UTC)


async def init_db(engine: AsyncEngine) -> None:
    """Phase-7 bootstrap: ``metadata.create_all`` (Alembic comes later)."""
    async with engine.begin() as conn:
        await conn.run_sync(metadata.create_all)


class TrialStore:
    """Repository over the runs/trials tables (one async engine per process)."""

    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine
        self._session = async_sessionmaker(engine, expire_on_commit=False)

    @classmethod
    def from_url(cls, database_url: str, **kwargs: Any) -> TrialStore:
        return cls(create_async_engine(database_url, **kwargs))

    # ------------------------------------------------------------- run fan-out

    async def create_run(self, run: Run, trial_msgs: list[dict[str, Any]]) -> int:
        """Insert the run row and fan out one queued trial row per message."""
        now = _now()
        async with self._session() as session, session.begin():
            await session.execute(
                sa.insert(runs).values(
                    run_id=run.run_id,
                    payload=run.model_dump(mode="json"),
                    created_at=now,
                )
            )
            if trial_msgs:
                await session.execute(
                    sa.insert(trials),
                    [
                        {
                            "trial_id": m["trial_id"],
                            "run_id": m["run_id"],
                            "scenario_id": m["scenario_id"],
                            "agent_config_id": m["agent_config_id"],
                            "perturbation_id": m.get("perturbation_id"),
                            "trial_index": m.get("trial_index", 0),
                            "state": TrialState.QUEUED,
                            "rerun_count": 0,
                            "resumed": False,
                            "updated_at": now,
                        }
                        for m in trial_msgs
                    ],
                )
        return len(trial_msgs)

    # ----------------------------------------------------------------- lookups

    async def get_trial(self, trial_id: str) -> dict[str, Any] | None:
        async with self._session() as session:
            row = (
                (await session.execute(sa.select(trials).where(trials.c.trial_id == trial_id)))
                .mappings()
                .first()
            )
            return dict(row) if row is not None else None

    # ------------------------------------------------------------------- claim

    async def claim_trial(self, trial_id: str) -> TrialState | None:
        """Claim a trial for execution: ``queued|running → running``.

        Uses ``SELECT … FOR UPDATE SKIP LOCKED`` so two consumers processing
        a duplicate delivery cannot both claim (the loser sees no row and
        backs off). Reclaiming a ``running`` trial is legal — that is the
        redelivery-after-crash path. Returns the state the row was claimed
        *from*, or None when the trial is not claimable (terminal, missing,
        mid-pipeline, or currently locked by another consumer).
        """
        async with self._session() as session, session.begin():
            row = (
                await session.execute(
                    sa.select(trials.c.state)
                    .where(
                        trials.c.trial_id == trial_id,
                        trials.c.state.in_([TrialState.QUEUED, TrialState.RUNNING]),
                    )
                    .with_for_update(skip_locked=True)
                )
            ).first()
            if row is None:
                return None
            prev = TrialState(row.state)
            await session.execute(
                sa.update(trials)
                .where(trials.c.trial_id == trial_id)
                .values(state=TrialState.RUNNING, updated_at=_now())
            )
            return prev

    # -------------------------------------------------------------- transition

    async def transition(
        self,
        trial_id: str,
        from_state: TrialState | str,
        to_state: TrialState | str,
        **fields: Any,
    ) -> None:
        """Compare-and-swap state change; ``fields`` are extra column updates.

        Raises :class:`IllegalTransition` for an edge outside §5.2 *before*
        touching the DB, and for a CAS miss (row not in ``from_state``).
        """
        from_state, to_state = TrialState(from_state), TrialState(to_state)
        if (from_state, to_state) not in LEGAL_TRANSITIONS:
            raise IllegalTransition(
                f"{trial_id}: illegal transition {from_state.value} -> {to_state.value}"
            )
        async with self._session() as session, session.begin():
            result = await session.execute(
                sa.update(trials)
                .where(trials.c.trial_id == trial_id, trials.c.state == from_state)
                .values(state=to_state, updated_at=_now(), **fields)
            )
            if result.rowcount != 1:
                actual = (
                    await session.execute(
                        sa.select(trials.c.state).where(trials.c.trial_id == trial_id)
                    )
                ).scalar_one_or_none()
                raise IllegalTransition(
                    f"{trial_id}: cannot move {from_state.value} -> {to_state.value}; "
                    f"row is in state {actual!r}"
                )

    # ---------------------------------------------------------------- counters

    async def run_counters(self, run_id: str) -> dict[str, Any]:
        """Run health: per-state counts, rerun rate, failed_infra count."""
        async with self._session() as session:
            state_rows = (
                await session.execute(
                    sa.select(trials.c.state, sa.func.count())
                    .where(trials.c.run_id == run_id)
                    .group_by(trials.c.state)
                )
            ).all()
            totals = (
                await session.execute(
                    sa.select(
                        sa.func.count(),
                        sa.func.coalesce(sa.func.sum(trials.c.rerun_count), 0),
                    ).where(trials.c.run_id == run_id)
                )
            ).one()
        by_state = {TrialState(state).value: count for state, count in state_rows}
        total, reruns = int(totals[0]), int(totals[1])
        return {
            "states": {s.value: by_state.get(s.value, 0) for s in TrialState},
            "trials": total,
            "reruns": reruns,
            "rerun_rate": (reruns / total) if total else 0.0,
            "failed_infra": by_state.get(TrialState.FAILED_INFRA.value, 0),
        }
