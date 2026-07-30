"""/health: liveness + orchestrator run-health snapshot passthrough."""

from __future__ import annotations

from fastapi import APIRouter, Request
from orchestrator import run_health

from ..models import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request, run_id: str | None = None) -> HealthResponse:
    """Plain liveness by default; with ``run_id``, the orchestrator §12
    run-health snapshot (states, rerun rate, failed_infra, DLQ/governor)."""
    if run_id is None:
        return HealthResponse()
    snapshot = await run_health(request.app.state.store, run_id)
    return HealthResponse(run=snapshot)
