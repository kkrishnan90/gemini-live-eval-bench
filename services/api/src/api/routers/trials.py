"""/trials/{id}: drill-down row (scores/rationales/gate) + artifact links."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ..models import ArtifactLinksResponse, TrialDetail
from ..storage import FakeGcsLinker, GcsStorageLinker, link_artifacts

router = APIRouter(prefix="/trials", tags=["trials"])


class RecordTrialRequest(BaseModel):
    state: str = "scored"
    end_reason: str | None = None
    gate: dict[str, Any] | None = None
    scores: dict[str, Any] | None = None
    artifacts: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None


@router.put("/{trial_id}/record", status_code=200)
async def record_trial(request: Request, trial_id: str, body: RecordTrialRequest) -> dict[str, Any]:
    import sqlalchemy as sa
    from orchestrator.db import TrialState, _now, trials

    store = request.app.state.store
    try:
        target_state = TrialState(body.state)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=(f"invalid trial state {body.state!r} (known: {[s.value for s in TrialState]})"),
        ) from exc
    values = {
        "state": target_state,
        "updated_at": _now(),
    }
    if body.end_reason is not None:
        values["end_reason"] = body.end_reason
    if body.gate is not None:
        values["gate"] = body.gate
    if body.scores is not None:
        values["scores"] = body.scores
    if body.artifacts is not None:
        values["artifacts"] = body.artifacts
    if body.usage is not None:
        values["usage"] = body.usage

    async with store._session() as session, session.begin():
        result = await session.execute(
            sa.update(trials).where(trials.c.trial_id == trial_id).values(**values)
        )
        if result.rowcount != 1:
            raise HTTPException(status_code=404, detail=f"trial {trial_id!r} not found")
    return {"ok": True, "trial_id": trial_id, "state": target_state.value}


async def _row(request: Request, trial_id: str) -> dict:
    row = await request.app.state.store.get_trial(trial_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"trial {trial_id!r} not found")
    return row


@router.get("/{trial_id}", response_model=TrialDetail)
async def get_trial(request: Request, trial_id: str) -> TrialDetail:
    row = await _row(request, trial_id)
    state = row["state"]
    return TrialDetail(
        condition=row.get("perturbation_id") or "clean",
        **{
            **row,
            "state": getattr(state, "value", state),
        },
    )


@router.get("/{trial_id}/artifacts", response_model=ArtifactLinksResponse)
async def get_artifacts(request: Request, trial_id: str) -> ArtifactLinksResponse:
    """Signed-URL-style artifact links via the configured StorageLinker.

    Local mode returns file paths / fake-gcs media URLs; real GCS V4
    signing lands in Phase 12 (see :mod:`api.storage`)."""
    row = await _row(request, trial_id)
    linker = request.app.state.linker
    if isinstance(linker, FakeGcsLinker):
        signing = "fake-gcs"
    elif isinstance(linker, GcsStorageLinker):
        signing = "gcs-v4"
    else:
        signing = "none-local"
    return ArtifactLinksResponse(
        trial_id=trial_id,
        links=link_artifacts(linker, row.get("artifacts")),
        signing=signing,
    )
