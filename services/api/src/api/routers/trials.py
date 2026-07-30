"""/trials/{id}: drill-down row (scores/rationales/gate) + artifact links."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from ..models import ArtifactLinksResponse, TrialDetail
from ..storage import FakeGcsLinker, GcsStorageLinker, link_artifacts

router = APIRouter(prefix="/trials", tags=["trials"])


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
