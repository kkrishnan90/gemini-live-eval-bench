"""/scenarios/generate: §14 wizard → scenario-gen Cloud Run Job kickoff.

Flow (see docs/live-eval-bench-gcp-reference.md §6/§14):

1. Validate the §4.3 input contract (``scenario_gen.intake``) → 422 with the
   friendly error list on failure.
2. Insert a ``generation_jobs`` row (status ``pending``; shared-schema
   contract in :mod:`api.db_ext`).
3. Upload the contract to ``gs://$ARTIFACTS_BUCKET/generations/{job_id}/``.
4. Execute the Cloud Run Job with GEN_* env overrides → status ``running``.

Local/dev mode: when no trigger is available (env ``SCENARIO_GEN_JOB_NAME``
unset and nothing injected via ``create_app(job_trigger=…)``), steps 3–4 are
skipped where impossible, the row stays ``pending`` and the response carries
``triggered: false`` — callers (and tests) can drive the pipeline manually
with ``python -m scenario_gen.job``.
"""

from __future__ import annotations

import asyncio
import inspect
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from scenario_gen.intake import InputContractError, validate_input_contract

from ..models import GenerateScenariosRequest, GenerationJobStatus, GenerationKickoffResponse

router = APIRouter(prefix="/scenarios", tags=["generation"])


async def _call(fn: Any, /, *args: Any) -> Any:
    """Invoke an injected or production callable; sync callables (the real
    google-cloud clients are blocking) run in a worker thread."""
    if inspect.iscoroutinefunction(fn):
        return await fn(*args)
    return await asyncio.to_thread(fn, *args)


@router.get("/generate", response_model=list[GenerationJobStatus])
async def list_generation_jobs(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
) -> list[GenerationJobStatus]:
    """Return recent generation jobs, newest first."""
    rows = await request.app.state.api_store.list_generation_jobs(limit)
    return [
        GenerationJobStatus(
            job_id=row["job_id"],
            status=row["status"],
            counts=row["counts"],
            error=row["error"],
            created_at=row["created_at"],
        )
        for row in rows
    ]


@router.post("/generate", response_model=GenerationKickoffResponse, status_code=202)
async def generate_scenarios(
    request: Request, body: GenerateScenariosRequest
) -> GenerationKickoffResponse:
    try:
        use_case = validate_input_contract(body.contract)
    except InputContractError as exc:
        raise HTTPException(status_code=422, detail={"errors": exc.errors}) from exc

    if body.n_multi > 0 and body.n_single < 2:
        raise HTTPException(
            status_code=422,
            detail={
                "errors": [
                    f"multi-intent scenarios are composed from at least 2 single-intent scenarios; "
                    f"requested n_single={body.n_single}"
                ]
            },
        )

    api_store = request.app.state.api_store

    # Persist the contract's agent configs so the run designer can list
    # them — onboarding is the only place most users ever define configs,
    # and generation must not leave the config store empty (upsert:
    # re-kickoffs update in place, existing config_ids win no duplicates).
    for cfg in use_case.agent_configs:
        await api_store.upsert_agent_config(cfg)

    job_id = str(uuid.uuid4())
    await api_store.create_generation_job(job_id, body.contract)

    contract_gcs = ""
    uploader = request.app.state.contract_uploader
    if uploader is not None:
        try:
            contract_gcs = await _call(uploader, job_id, body.contract)
        except Exception as exc:  # noqa: BLE001 — surfaced on the job row
            await api_store.set_generation_job_status(
                job_id, "failed", error=f"contract upload failed: {exc}"
            )
            raise HTTPException(status_code=502, detail=f"contract upload failed: {exc}") from exc

    trigger = request.app.state.job_trigger
    if trigger is None:
        # Local/dev mode: no Cloud Run Job configured — leave "pending".
        return GenerationKickoffResponse(job_id=job_id, triggered=False)

    env = {
        "GEN_JOB_ID": job_id,
        "GEN_CONTRACT_GCS": contract_gcs,
        "GEN_N_SINGLE": str(body.n_single),
        "GEN_N_MULTI": str(body.n_multi),
        "GEN_N_ADVERSARIAL": str(body.n_adversarial),
    }
    try:
        await _call(trigger, env)
    except Exception as exc:  # noqa: BLE001 — surfaced on the job row
        await api_store.set_generation_job_status(
            job_id, "failed", error=f"job trigger failed: {exc}"
        )
        raise HTTPException(
            status_code=502, detail=f"scenario-gen job trigger failed: {exc}"
        ) from exc

    await api_store.set_generation_job_status(job_id, "running")
    return GenerationKickoffResponse(job_id=job_id, triggered=True)


@router.get("/generate/{job_id}", response_model=GenerationJobStatus)
async def generation_job_status(request: Request, job_id: str) -> GenerationJobStatus:
    row = await request.app.state.api_store.get_generation_job(job_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"generation job {job_id!r} not found")
    return GenerationJobStatus(
        job_id=row["job_id"],
        status=row["status"],
        counts=row["counts"],
        error=row["error"],
        created_at=row["created_at"],
    )
