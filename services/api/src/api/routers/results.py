"""/runs/{id}/results: §10 aggregates + perturbation delta grid."""

from __future__ import annotations

from eval_schemas import Run
from fastapi import APIRouter, HTTPException, Request

from ..aggregate import SeriesIdentityError, build_deltas, build_results
from ..evidence_gate import EvidenceInstrumentError, verified_run_series_key
from ..models import DeltasResponse, ResultsResponse

router = APIRouter(prefix="/runs/{run_id}/results", tags=["results"])


async def _run_and_trials(request: Request, run_id: str):
    api_store = request.app.state.api_store
    row = await api_store.get_run(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"run {run_id!r} not found")
    run = Run.model_validate(row["payload"])
    return run, await api_store.list_trials(run_id)


@router.get("", response_model=ResultsResponse)
async def results(
    request: Request, run_id: str, resamples: int = 1_000, seed: int = 0
) -> ResultsResponse:
    """pass@1/@k/^k + CIs + reliability gap per dimension × config × condition.

    ``resamples`` defaults to 1,000 for interactive latency; pass 10,000 for
    the §10 report-grade CIs. Same seed + data ⇒ identical CIs.
    """
    run, trial_rows = await _run_and_trials(request, run_id)
    try:
        expected_series_key = verified_run_series_key(run)
        cells = build_results(
            trial_rows,
            run.thresholds,
            resamples=resamples,
            seed=seed,
            expected_series_key=expected_series_key,
        )
    except (EvidenceInstrumentError, SeriesIdentityError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return ResultsResponse(
        run_id=run_id,
        instrument_series_key=expected_series_key,
        thresholds=run.thresholds,
        resamples=resamples,
        seed=seed,
        cells=cells,
    )


@router.get("/deltas", response_model=DeltasResponse)
async def deltas(
    request: Request,
    run_id: str,
    alpha: float = 0.05,
    permutations: int = 10_000,
    seed: int = 0,
) -> DeltasResponse:
    """Paired clean-vs-condition deltas, sign-flip permutation p-values,
    Holm–Bonferroni corrected across the whole config × metric grid."""
    run, trial_rows = await _run_and_trials(request, run_id)
    try:
        expected_series_key = verified_run_series_key(run)
        report = build_deltas(
            trial_rows,
            run.thresholds,
            alpha=alpha,
            n_permutations=permutations,
            seed=seed,
            expected_series_key=expected_series_key,
        )
    except (EvidenceInstrumentError, SeriesIdentityError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return DeltasResponse(run_id=run_id, instrument_series_key=expected_series_key, **report)
