"""FastAPI application factory for the Live Eval Bench API (Phase 9).

Everything injectable for tests: the TrialStore (any async SQLAlchemy URL —
unit tests use aiosqlite, the compose stack uses Postgres), the orchestrator
launch callable (``publish_trials`` in production, a stub in tests), the
StorageLinker, the monitor poll interval, and the IAP auth stub toggle
(``ENABLE_IAP=1`` env or the ``enable_iap`` argument).
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any

from fastapi import FastAPI
from orchestrator import TrialStore, init_db

from .auth import IapAuthMiddleware
from .db_ext import ApiStore
from .routers import agent_configs, generation, health, monitor, results, runs, scenarios, trials
from .storage import GcsStorageLinker, LocalStorageLinker, StorageLinker

__all__ = ["create_app"]

DEFAULT_DATABASE_URL = "postgresql+asyncpg://eval:eval@localhost:5432/eval"


def _default_launch() -> Callable[[list[dict[str, Any]]], Any] | None:
    """Production default for the run-launch callable (fix for the deployed
    POST /runs?launch=true no-op): when a GCP project is configured, publish
    to the trials topic via ``orchestrator.fanout.publish_trials``. Returns
    None (launching disabled, runs still persist) when ``DISABLE_LAUNCH=1``
    or no ``GOOGLE_CLOUD_PROJECT`` is set (local/dev without an emulator)."""
    if os.environ.get("DISABLE_LAUNCH", "0") == "1":
        return None
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project:
        return None
    topic_id = os.environ.get("TRIALS_TOPIC", "gemini-live-eval-trials")

    def launch(messages: list[dict[str, Any]]) -> int:
        from orchestrator import fanout  # deferred: heavy pubsub import

        return fanout.publish_trials(messages, project=project, topic_id=topic_id)

    return launch


def create_app(
    store: TrialStore | None = None,
    *,
    database_url: str | None = None,
    launch: Callable[[list[dict[str, Any]]], Any] | None = None,
    storage_linker: StorageLinker | None = None,
    poll_interval: float = 2.0,
    enable_iap: bool | None = None,
    create_tables: bool | None = None,
    job_trigger: Callable[[dict[str, str]], Any] | None = None,
    contract_uploader: Callable[[str, dict[str, Any]], str] | None = None,
) -> FastAPI:
    """Build the API app. ``launch`` is the orchestrator fan-out callable
    (e.g. ``functools.partial(orchestrator.publish_trials)``). When not
    injected, the production default from :func:`_default_launch` applies
    (real Pub/Sub publish iff ``GOOGLE_CLOUD_PROJECT`` is set and
    ``DISABLE_LAUNCH`` != 1); otherwise launching is disabled (runs are
    still persisted, ``launched: false``).

    ``job_trigger``/``contract_uploader`` back POST /scenarios/generate:
    production defaults come from env (``SCENARIO_GEN_JOB_NAME`` → Cloud Run
    Job execution, ``ARTIFACTS_BUCKET`` → GCS contract upload); tests inject
    fakes. With neither env nor injection the endpoint runs in local/dev
    mode (job row stays ``pending``, response carries ``triggered: false``).
    """
    if store is None:
        url = database_url or os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
        password = os.environ.get("DB_PASSWORD")
        if password and "@" in url:
            # Cloud Run passes the secret separately; merge it into the URL
            # when the URL carries no password (user@host -> user:pw@host).
            scheme, rest = url.split("://", 1)
            creds, host = rest.split("@", 1)
            if ":" not in creds:
                from urllib.parse import quote

                url = f"{scheme}://{creds}:{quote(password, safe='')}@{host}"
        store = TrialStore.from_url(url)

    if create_tables is None:
        # Cloud Run runs the bare factory: create_all is idempotent and the
        # api owns the scenarios table (db_ext), which the orchestrator's own
        # init never creates — so default ON unless explicitly disabled.
        create_tables = os.environ.get("API_CREATE_TABLES", "1") == "1"

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if create_tables:
            await init_db(store.engine)
        yield

    app = FastAPI(
        title="Live Eval Bench API",
        version="0.1.0",
        description="EVA-Bench-style evaluation platform for gemini-live-2.5-flash-native-audio",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.api_store = ApiStore(store.engine)
    # Cloud Run starts the bare factory (no injected launch): default to the
    # real Pub/Sub fan-out when a project env is present, unless explicitly
    # disabled. Tests keep injecting stubs (or None + no project env).
    app.state.launch = launch if launch is not None else _default_launch()
    if storage_linker is not None:
        app.state.linker = storage_linker
    elif bucket := os.environ.get("ARTIFACTS_BUCKET"):
        # Signed links must outlive a drill-down listening session; the SPA
        # re-requests fresh links before this TTL elapses.
        ttl = int(os.environ.get("SIGNED_URL_TTL_SECONDS", "3600"))
        app.state.linker = GcsStorageLinker(bucket, expiry=timedelta(seconds=ttl))
    else:
        app.state.linker = LocalStorageLinker()
    app.state.poll_interval = poll_interval

    if job_trigger is None and (job_name := os.environ.get("SCENARIO_GEN_JOB_NAME")):
        from .genjob import cloud_run_job_trigger

        job_trigger = cloud_run_job_trigger(job_name)
    if contract_uploader is None and (bucket := os.environ.get("ARTIFACTS_BUCKET")):
        from .genjob import gcs_contract_uploader

        contract_uploader = gcs_contract_uploader(bucket)
    app.state.job_trigger = job_trigger
    app.state.contract_uploader = contract_uploader

    app.include_router(runs.router)
    app.include_router(agent_configs.router)
    app.include_router(results.router)
    app.include_router(trials.router)
    app.include_router(generation.router)
    app.include_router(scenarios.router)
    app.include_router(monitor.router)
    app.include_router(health.router)

    iap_enabled = enable_iap if enable_iap is not None else os.environ.get("ENABLE_IAP", "0") == "1"
    app.add_middleware(IapAuthMiddleware, enabled=iap_enabled)
    return app
