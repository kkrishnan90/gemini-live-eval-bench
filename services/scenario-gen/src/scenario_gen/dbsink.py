"""DB sink for the scenario-gen Cloud Run Job: raw-SQL writes into the
API-owned tables.

SHARED-SCHEMA CONTRACT — the authoritative table definitions live in
``services/api/src/api/db_ext.py`` (SQLAlchemy Core on the orchestrator
metadata). scenario-gen deliberately does NOT import the api package: this
module talks to the SAME tables with raw ``sqlalchemy.text()`` statements so
the job image stays free of the api/orchestrator dependency tree. Columns
written here (any change must be mirrored in api.db_ext, and vice versa):

``scenarios``
    scenario_id TEXT PK · payload JSON (full ``eval_schemas.Scenario``
    ``model_dump(mode="json")``) · status TEXT (mirrors
    ``scenario.review.status``) · updated_at TIMESTAMPTZ

``generation_jobs``
    job_id TEXT PK · status TEXT pending|running|done|failed · contract JSON
    (written by the API at kickoff; never touched here) · counts JSON
    nullable (``PoolReport.counts`` dump) · error TEXT nullable ·
    created_at TIMESTAMPTZ

The shared-schema proof lives in ``services/api/tests`` (dbsink-inserted
scenarios are read back through the api's ``/scenarios`` route).

Connection: ``DATABASE_URL`` + separately-delivered ``DB_PASSWORD``, merged
by :func:`effective_database_url` — the exact logic of
``orchestrator.config.OrchestratorSettings.effective_database_url``, copied
locally instead of importing the orchestrator package.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
from eval_schemas import Scenario
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

__all__ = ["DbSink", "effective_database_url"]


def effective_database_url(url: str, password: str | None) -> str:
    """Merge the separately-delivered DB password into the URL (Cloud Run
    passes DB_PASSWORD from Secret Manager; the URL itself carries no
    password). Copied verbatim from orchestrator.config (see docstring)."""
    if password and "@" in url:
        scheme, rest = url.split("://", 1)
        creds, host = rest.split("@", 1)
        if ":" not in creds:
            from urllib.parse import quote

            return f"{scheme}://{creds}:{quote(password, safe='')}@{host}"
    return url


# JSON params typed explicitly so text() statements serialize dicts the same
# way api.db_ext's JSONVariant columns expect (JSONB on Postgres, TEXT-JSON
# on sqlite).
_JSON = sa.JSON(none_as_null=True)

_INSERT_SCENARIO = sa.text(
    # Idempotent: generated ids are deterministic per contract, so re-running
    # generation must skip (never overwrite) scenarios already in the table —
    # the existing row may carry review state. Works on Postgres and SQLite.
    "INSERT INTO scenarios (scenario_id, payload, status, updated_at) "
    "VALUES (:scenario_id, :payload, :status, :updated_at) "
    "ON CONFLICT (scenario_id) DO NOTHING"
).bindparams(sa.bindparam("payload", type_=_JSON))

_UPDATE_JOB = sa.text(
    "UPDATE generation_jobs SET status = :status, counts = :counts, error = :error "
    "WHERE job_id = :job_id"
).bindparams(sa.bindparam("counts", type_=_JSON))


class DbSink:
    """Writes pipeline output into the shared tables (see module docstring)."""

    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    @classmethod
    def from_url(cls, database_url: str, password: str | None = None) -> DbSink:
        return cls(create_async_engine(effective_database_url(database_url, password)))

    async def insert_scenario(self, scenario: Scenario) -> bool:
        """Insert one approved-candidate scenario.

        Returns True if inserted, False if a row with this scenario_id
        already existed (skipped — deterministic ids make regeneration
        collide by design; the existing row wins because it may carry
        review state)."""
        async with self.engine.begin() as conn:
            result = await conn.execute(
                _INSERT_SCENARIO,
                {
                    "scenario_id": scenario.scenario_id,
                    "payload": scenario.model_dump(mode="json"),
                    "status": scenario.review.status,
                    "updated_at": datetime.now(UTC),
                },
            )
            return bool(result.rowcount)

    async def set_job_status(
        self,
        job_id: str,
        status: str,
        *,
        counts: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        """Transition the generation_jobs row (running → done|failed)."""
        async with self.engine.begin() as conn:
            await conn.execute(
                _UPDATE_JOB,
                {"job_id": job_id, "status": status, "counts": counts, "error": error},
            )

    async def dispose(self) -> None:
        await self.engine.dispose()
