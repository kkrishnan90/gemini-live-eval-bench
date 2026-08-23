"""API persistence extensions over the orchestrator schema.

The runs/trials tables and the §5.2 state machine live in
:mod:`orchestrator.db` — the API READS through them and never redefines
them. This module adds the one table the API owns (``scenarios``, backing
the §14 scenario studio) by registering it on the orchestrator ``MetaData``,
so a single ``orchestrator.init_db`` bootstraps the whole schema (Alembic
migrations are still deferred, same as Phase 7).

Review semantics mirror ``scenario_gen.mark_reviewed`` (approve → status
``approved``, discard → ``rejected``, reviewer + ``reviewed_at`` stamped) —
reimplemented here rather than imported, because ``scenario_gen`` drags in
the generation-pipeline dependency tree the API does not need.

SHARED-SCHEMA CONTRACT (scenario-gen ``dbsink`` writes these tables via raw
SQL — see ``services/scenario-gen/src/scenario_gen/dbsink.py``; any column
change here MUST be mirrored there):

``scenarios``
    scenario_id TEXT PK · payload JSON (full ``eval_schemas.Scenario`` dump,
    ``model_dump(mode="json")``) · status TEXT (mirrors
    ``scenario.review.status``) · updated_at TIMESTAMPTZ

``generation_jobs`` (§14 scenario-generation kickoff; one row per
``POST /scenarios/generate``)
    job_id TEXT PK (uuid4) · status TEXT pending|running|done|failed ·
    contract JSON (the §4.3 input contract as submitted) · counts JSON
    nullable (``PoolReport.counts`` dump: generated / passed_consistency /
    discarded / stress_passed) · error TEXT nullable (failure message) ·
    created_at TIMESTAMPTZ

``agent_configs`` (server-side AgentConfig store: runs carry only id
strings, so the orchestrator's DB-backed ``config_resolver`` reads full
configs from here — see ``orchestrator.resolvers``)
    config_id TEXT PK · payload JSON (full ``eval_schemas.AgentConfig``
    dump, ``model_dump(mode="json")``) · updated_at TIMESTAMPTZ
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
from eval_schemas import AgentConfig, Scenario
from orchestrator.db import JSONVariant, metadata, runs, trials
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

__all__ = ["ApiStore", "agent_configs", "generation_jobs", "scenarios"]

scenarios = sa.Table(
    "scenarios",
    metadata,
    sa.Column("scenario_id", sa.String, primary_key=True),
    sa.Column("payload", JSONVariant, nullable=False),  # full eval_schemas.Scenario dump
    sa.Column("status", sa.String, nullable=False, default="pending", index=True),
    sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
)

#: One row per scenario-generation kickoff. Written by the API (insert +
#: running/failed transitions around the Cloud Run Job trigger) AND by the
#: scenario-gen job itself (running → done|failed, via raw SQL in dbsink.py —
#: see the module docstring's shared-schema contract).
generation_jobs = sa.Table(
    "generation_jobs",
    metadata,
    sa.Column("job_id", sa.String, primary_key=True),
    sa.Column("status", sa.String, nullable=False, default="pending", index=True),
    sa.Column("contract", JSONVariant, nullable=False),  # §4.3 input contract
    sa.Column("counts", JSONVariant, nullable=True),  # PoolReport.counts dump
    sa.Column("error", sa.String, nullable=True),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
)

#: Server-side AgentConfig store (§4.3 configs under test). Written by the
#: API (PUT /agent-configs/{id} and the POST /runs agent_configs upsert);
#: read by the orchestrator's DB-backed config_resolver via raw SQL.
agent_configs = sa.Table(
    "agent_configs",
    metadata,
    sa.Column("config_id", sa.String, primary_key=True),
    sa.Column("payload", JSONVariant, nullable=False),  # full eval_schemas.AgentConfig dump
    sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
)


def _now() -> datetime:
    return datetime.now(UTC)


class ApiStore:
    """Read/query layer for the API + CRUD for the ``scenarios`` table."""

    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine
        self._session = async_sessionmaker(engine, expire_on_commit=False)

    # -------------------------------------------------------------------- runs

    async def list_runs(self) -> list[dict[str, Any]]:
        async with self._session() as session:
            rows = (
                (await session.execute(sa.select(runs).order_by(runs.c.created_at.desc())))
                .mappings()
                .all()
            )
            return [dict(r) for r in rows]

    async def get_run(self, run_id: str) -> dict[str, Any] | None:
        async with self._session() as session:
            row = (
                (await session.execute(sa.select(runs).where(runs.c.run_id == run_id)))
                .mappings()
                .first()
            )
            return dict(row) if row is not None else None

    async def set_run_payload(self, run_id: str, payload: dict[str, Any]) -> None:
        """Persist an updated Run payload (e.g. new thresholds after a
        recompute). Trial rows — raw scores included — are never written."""
        async with self._session() as session, session.begin():
            await session.execute(
                sa.update(runs).where(runs.c.run_id == run_id).values(payload=payload)
            )

    # ------------------------------------------------------------------ trials

    async def list_trials(self, run_id: str) -> list[dict[str, Any]]:
        async with self._session() as session:
            rows = (
                (
                    await session.execute(
                        sa.select(trials)
                        .where(trials.c.run_id == run_id)
                        .order_by(trials.c.trial_id)
                    )
                )
                .mappings()
                .all()
            )
            return [dict(r) for r in rows]

    async def trial_states(self, run_id: str) -> dict[str, str]:
        """Lightweight ``{trial_id: state}`` map for the monitor poll loop."""
        async with self._session() as session:
            rows = (
                await session.execute(
                    sa.select(trials.c.trial_id, trials.c.state).where(trials.c.run_id == run_id)
                )
            ).all()
            return {trial_id: str(getattr(state, "value", state)) for trial_id, state in rows}

    # --------------------------------------------------------------- scenarios

    async def upsert_scenario(self, scenario: Scenario, *, create_only: bool = False) -> bool:
        """Insert or replace a scenario. Returns False when ``create_only``
        and the id already exists."""
        payload = scenario.model_dump(mode="json")
        async with self._session() as session, session.begin():
            existing = (
                await session.execute(
                    sa.select(scenarios.c.scenario_id).where(
                        scenarios.c.scenario_id == scenario.scenario_id
                    )
                )
            ).first()
            if existing is not None:
                if create_only:
                    return False
                await session.execute(
                    sa.update(scenarios)
                    .where(scenarios.c.scenario_id == scenario.scenario_id)
                    .values(payload=payload, status=scenario.review.status, updated_at=_now())
                )
            else:
                await session.execute(
                    sa.insert(scenarios).values(
                        scenario_id=scenario.scenario_id,
                        payload=payload,
                        status=scenario.review.status,
                        updated_at=_now(),
                    )
                )
            return True

    async def get_scenario(self, scenario_id: str) -> dict[str, Any] | None:
        async with self._session() as session:
            row = (
                (
                    await session.execute(
                        sa.select(scenarios).where(scenarios.c.scenario_id == scenario_id)
                    )
                )
                .mappings()
                .first()
            )
            return dict(row) if row is not None else None

    async def list_scenarios(self, status: str | None = None) -> list[dict[str, Any]]:
        stmt = sa.select(scenarios).order_by(scenarios.c.scenario_id)
        if status is not None:
            stmt = stmt.where(scenarios.c.status == status)
        async with self._session() as session:
            return [dict(r) for r in (await session.execute(stmt)).mappings().all()]

    async def delete_scenario(self, scenario_id: str) -> bool:
        async with self._session() as session, session.begin():
            result = await session.execute(
                sa.delete(scenarios).where(scenarios.c.scenario_id == scenario_id)
            )
            return result.rowcount == 1

    # ------------------------------------------------------------ agent configs

    async def upsert_agent_configs(self, configs: list[AgentConfig]) -> None:
        """Insert-or-replace agent configs in ONE transaction (all or nothing —
        used by both PUT /agent-configs/{id} and the POST /runs upsert)."""
        if not configs:
            return
        now = _now()
        async with self._session() as session, session.begin():
            for config in configs:
                payload = config.model_dump(mode="json")
                result = await session.execute(
                    sa.update(agent_configs)
                    .where(agent_configs.c.config_id == config.config_id)
                    .values(payload=payload, updated_at=now)
                )
                if result.rowcount == 0:
                    await session.execute(
                        sa.insert(agent_configs).values(
                            config_id=config.config_id, payload=payload, updated_at=now
                        )
                    )

    async def upsert_agent_config(self, config: AgentConfig) -> None:
        await self.upsert_agent_configs([config])

    async def get_agent_config(self, config_id: str) -> dict[str, Any] | None:
        async with self._session() as session:
            row = (
                (
                    await session.execute(
                        sa.select(agent_configs).where(agent_configs.c.config_id == config_id)
                    )
                )
                .mappings()
                .first()
            )
            return dict(row) if row is not None else None

    async def list_agent_configs(self) -> list[dict[str, Any]]:
        stmt = sa.select(agent_configs).order_by(agent_configs.c.config_id)
        async with self._session() as session:
            return [dict(r) for r in (await session.execute(stmt)).mappings().all()]

    async def missing_agent_config_ids(self, config_ids: list[str]) -> list[str]:
        """Return referenced config ids that are not present in the store."""
        requested = set(config_ids)
        if not requested:
            return []
        async with self._session() as session:
            found = set(
                (
                    await session.execute(
                        sa.select(agent_configs.c.config_id).where(
                            agent_configs.c.config_id.in_(requested)
                        )
                    )
                ).scalars()
            )
        return sorted(requested - found)

    # --------------------------------------------------------- generation jobs

    async def create_generation_job(self, job_id: str, contract: dict[str, Any]) -> None:
        async with self._session() as session, session.begin():
            await session.execute(
                sa.insert(generation_jobs).values(
                    job_id=job_id,
                    status="pending",
                    contract=contract,
                    counts=None,
                    error=None,
                    created_at=_now(),
                )
            )

    async def set_generation_job_status(
        self,
        job_id: str,
        status: str,
        *,
        counts: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        async with self._session() as session, session.begin():
            await session.execute(
                sa.update(generation_jobs)
                .where(generation_jobs.c.job_id == job_id)
                .values(status=status, counts=counts, error=error)
            )

    async def get_generation_job(self, job_id: str) -> dict[str, Any] | None:
        async with self._session() as session:
            row = (
                (
                    await session.execute(
                        sa.select(generation_jobs).where(generation_jobs.c.job_id == job_id)
                    )
                )
                .mappings()
                .first()
            )
            return dict(row) if row is not None else None

    async def list_generation_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        stmt = sa.select(generation_jobs).order_by(generation_jobs.c.created_at.desc()).limit(limit)
        async with self._session() as session:
            return [dict(r) for r in (await session.execute(stmt)).mappings().all()]

    async def review_scenario(
        self,
        scenario_id: str,
        *,
        approved: bool,
        reviewer: str,
        comments: str | None = None,
    ) -> dict[str, Any] | None:
        """``mark_reviewed`` semantics: approve → approved, discard → rejected."""
        row = await self.get_scenario(scenario_id)
        if row is None:
            return None
        scenario = Scenario.model_validate(row["payload"])
        scenario.review.status = "approved" if approved else "rejected"
        scenario.review.reviewer = reviewer
        scenario.review.reviewed_at = _now().isoformat()
        if comments is not None:
            scenario.review.comments = comments
        await self.upsert_scenario(scenario)
        return await self.get_scenario(scenario_id)

    async def mark_scenario_needs_edit(
        self,
        scenario_id: str,
        *,
        reviewer: str,
        comments: str | None = None,
    ) -> dict[str, Any] | None:
        """Persist a failed approval attempt without granting approval."""

        row = await self.get_scenario(scenario_id)
        if row is None:
            return None
        scenario = Scenario.model_validate(row["payload"])
        scenario.review.status = "needs_edit"
        scenario.review.reviewer = reviewer
        scenario.review.reviewed_at = _now().isoformat()
        if comments is not None:
            scenario.review.comments = comments
        await self.upsert_scenario(scenario)
        return await self.get_scenario(scenario_id)
