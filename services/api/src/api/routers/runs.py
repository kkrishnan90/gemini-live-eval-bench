"""/runs: create (+cost estimate, optional launch), list/detail, recompute."""

from __future__ import annotations

from eval_aggregation import ThresholdSet, estimate_run, recompute
from eval_schemas import Run, Scenario
from fastapi import APIRouter, HTTPException, Request, Response
from orchestrator import plan_trials, resolve_perturbation
from sqlalchemy.exc import IntegrityError

from ..aggregate import SeriesIdentityError, build_results
from ..evidence_gate import (
    EvidenceInstrumentError,
    snapshot_evidence_instrument,
    validate_run_scenarios,
    validation_detail,
    verified_run_series_key,
)
from ..models import (
    CostEstimateModel,
    RecomputeRequest,
    RecomputeResponse,
    RunCreatedResponse,
    RunCreateRequest,
    RunDetail,
    RunSummary,
)

router = APIRouter(prefix="/runs", tags=["runs"])


@router.post("", response_model=RunCreatedResponse, status_code=201)
async def create_run(
    request: Request,
    body: RunCreateRequest | Run,
    launch: bool = False,
    avg_minutes: float = 4.0,
    republish: bool = False,
) -> RunCreatedResponse:
    """Validate the Run, price it (§15), persist + fan out trial rows, and
    optionally hand the messages to the injected orchestrator launch callable.

    Body is either a bare ``Run`` or the :class:`RunCreateRequest` wrapper
    carrying full ``agent_configs`` (upserted transactionally before fan-out).

    ``?launch=true&republish=true`` is the redelivery path: when the run
    already exists and ALL its trials are still queued, the existing queued
    trial messages are re-published instead of returning 409 (used after a
    502 publish failure — the rows persist, only the publish is retried).
    """
    if isinstance(body, RunCreateRequest):
        run = body.run
        extra_configs = body.agent_configs
        launch = launch or body.launch
        avg_minutes = body.avg_minutes if avg_minutes == 4.0 else avg_minutes
    else:
        run = body
        extra_configs = []

    invalid_perturbations: list[str] = []
    for perturbation_id in run.perturbations:
        try:
            resolve_perturbation(perturbation_id)
        except LookupError:
            invalid_perturbations.append(perturbation_id)
    if invalid_perturbations:
        raise HTTPException(
            status_code=422,
            detail=f"unknown perturbation ids: {invalid_perturbations}",
        )

    scenario_rows = [
        await request.app.state.api_store.get_scenario(scenario_id)
        for scenario_id in run.scenario_set
    ]
    invalid_scenarios = [
        scenario_id
        for scenario_id, row in zip(run.scenario_set, scenario_rows, strict=True)
        if row is None or row["status"] != "approved"
    ]
    if invalid_scenarios:
        raise HTTPException(
            status_code=422,
            detail=f"unknown or unapproved scenario ids: {invalid_scenarios}",
        )

    resolved_scenarios = [
        Scenario.model_validate(row["payload"]) for row in scenario_rows if row is not None
    ]
    invalid_evidence = validate_run_scenarios(
        resolved_scenarios,
        run.simulator_config,
    )
    if invalid_evidence:
        raise HTTPException(
            status_code=422,
            detail=validation_detail(
                invalid_evidence,
                mode=run.simulator_config.condition_evidence_mode,
                message="run scenarios violate the selected condition-evidence contract",
            ),
        )

    inline_ids = {config.config_id for config in extra_configs}
    missing_configs = [
        config_id
        for config_id in await request.app.state.api_store.missing_agent_config_ids(
            run.agent_config_ids
        )
        if config_id not in inline_ids
    ]
    if missing_configs:
        raise HTTPException(
            status_code=422,
            detail=(
                "unknown agent_config_ids: "
                f"{missing_configs}; store them via PUT /agent-configs/{{config_id}} "
                "or include full agent_configs in the run request"
            ),
        )

    snapshot_evidence_instrument(run)

    estimate = estimate_run(
        n_scenarios=len(run.scenario_set),
        k_clean=run.k_clean,
        perturbations=run.perturbations,
        k_pert=run.k_perturbed,
        avg_minutes=avg_minutes,
        n_configs=len(run.agent_config_ids),
        simulator_backend=run.simulator_config.backend,
    )
    run.estimates.trials = estimate.trials
    run.estimates.cost_usd = estimate.total_usd
    run.estimates.wall_clock_minutes = estimate.total_minutes

    if extra_configs:
        # One transaction: the run designer's configs land before any trial
        # message can reference them.
        await request.app.state.api_store.upsert_agent_configs(extra_configs)

    launch_fn = request.app.state.launch
    messages = plan_trials(run)
    try:
        await request.app.state.store.create_run(run, messages)
    except IntegrityError as exc:
        if launch and republish and launch_fn is not None:
            messages = await _queued_messages_or_409(request, run.run_id, exc)
        else:
            raise HTTPException(
                status_code=409, detail=f"run {run.run_id!r} already exists"
            ) from exc

    launched = False
    if launch and launch_fn is not None:
        try:
            launch_fn(messages)
        except Exception as exc:  # noqa: BLE001 — surface broker failures as 502
            raise HTTPException(
                status_code=502,
                detail=(
                    f"run {run.run_id!r} persisted with {len(messages)} queued trials, but "
                    f"publishing to the trials topic failed: {exc}. Re-POST the same run with "
                    "?launch=true&republish=true to re-publish the queued trials."
                ),
            ) from exc
        launched = True
    return RunCreatedResponse(
        run_id=run.run_id,
        trials_planned=len(messages),
        launched=launched,
        estimate=CostEstimateModel(**estimate.to_dict()),
    )


async def _queued_messages_or_409(request: Request, run_id: str, exc: Exception) -> list[dict]:
    """Republish path: rebuild the trial messages of an EXISTING run from its
    rows, but only when every trial is still queued (nothing consumed yet)."""
    rows = await request.app.state.api_store.list_trials(run_id)
    states = {str(getattr(r["state"], "value", r["state"])) for r in rows}
    if not rows or states != {"queued"}:
        raise HTTPException(
            status_code=409,
            detail=(
                f"run {run_id!r} already exists and its trials are not all queued "
                f"(states: {sorted(states)}) — republish refused"
            ),
        ) from exc
    run_row = await request.app.state.api_store.get_run(run_id)
    if run_row is None:  # defensive: trials cannot legitimately outlive the run row
        raise HTTPException(status_code=409, detail=f"run {run_id!r} payload vanished") from exc
    # Re-plan from the immutable stored Run instead of reconstructing a
    # legacy six-field message from trial rows. This preserves the simulator
    # snapshot/hash and deterministic per-trial seed on publish retries.
    return plan_trials(Run.model_validate(run_row["payload"]))


@router.get("", response_model=list[RunSummary])
async def list_runs(request: Request) -> list[RunSummary]:
    api_store = request.app.state.api_store
    store = request.app.state.store
    out: list[RunSummary] = []
    for row in await api_store.list_runs():
        counters = await store.run_counters(row["run_id"])
        out.append(
            RunSummary(
                run_id=row["run_id"],
                created_at=row["created_at"],
                states=counters["states"],
                trials=counters["trials"],
                rerun_rate=counters["rerun_rate"],
                failed_infra=counters["failed_infra"],
            )
        )
    return out


@router.get("/{run_id}", response_model=RunDetail)
async def get_run(request: Request, run_id: str) -> RunDetail:
    row = await request.app.state.api_store.get_run(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"run {run_id!r} not found")
    counters = await request.app.state.store.run_counters(run_id)
    return RunDetail(
        run_id=run_id,
        created_at=row["created_at"],
        payload=Run.model_validate(row["payload"]),
        states=counters["states"],
        trials=counters["trials"],
        rerun_rate=counters["rerun_rate"],
        failed_infra=counters["failed_infra"],
    )


@router.post("/{run_id}/recompute-thresholds", response_model=RecomputeResponse)
async def recompute_thresholds(
    request: Request, run_id: str, body: RecomputeRequest
) -> RecomputeResponse:
    """Apply threshold overrides and recompute passes + aggregates from the
    STORED raw scores. Raw scores are immutable (§10): trial rows are only
    read; at most the run payload's thresholds are updated (``persist``)."""
    api_store = request.app.state.api_store
    row = await api_store.get_run(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"run {run_id!r} not found")
    run = Run.model_validate(row["payload"])
    merged = dict(run.thresholds)
    try:
        tset = ThresholdSet.with_overrides({**merged, **body.overrides})
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    trial_rows = await api_store.list_trials(run_id)
    # failed_infra is run health, never quality evidence (§10): exclude it
    # from the per-trial pass records exactly as passes_by_scenario does for
    # the aggregates, so drill-down rows and cell denominators agree.
    scored = [
        t
        for t in trial_rows
        if t.get("scores") is not None
        and str(getattr(t.get("state"), "value", t.get("state"))) != "failed_infra"
    ]
    per_trial = recompute(scored, tset)
    try:
        expected_series_key = verified_run_series_key(run)
        cells = build_results(
            trial_rows,
            tset,
            resamples=body.resamples,
            seed=body.seed,
            expected_series_key=expected_series_key,
        )
    except (EvidenceInstrumentError, SeriesIdentityError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    persisted = False
    if body.persist:
        run.thresholds = dict(tset.values)
        await api_store.set_run_payload(run_id, run.model_dump(mode="json"))
        persisted = True
    return RecomputeResponse(
        run_id=run_id,
        instrument_series_key=expected_series_key,
        thresholds=dict(tset.values),
        persisted=persisted,
        per_trial=per_trial,
        cells=cells,
    )


@router.delete("/{run_id}", status_code=204, response_class=Response)
async def delete_run(request: Request, run_id: str) -> Response:
    import sqlalchemy as sa
    from orchestrator.db import runs, trials

    store = request.app.state.store
    async with store._session() as session, session.begin():
        await session.execute(sa.delete(trials).where(trials.c.run_id == run_id))
        result = await session.execute(sa.delete(runs).where(runs.c.run_id == run_id))
        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail=f"run {run_id!r} not found")
    return Response(status_code=204)
