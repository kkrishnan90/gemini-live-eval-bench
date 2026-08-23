"""/scenarios: CRUD + the §14 studio review actions (approve / discard)."""

from __future__ import annotations

from eval_schemas import Scenario
from fastapi import APIRouter, HTTPException, Request, Response

from ..evidence_gate import (
    approval_validation_report,
    is_typed_evidence_candidate,
    validation_detail,
)
from ..models import ReviewRequest, ScenarioEnvelope

router = APIRouter(prefix="/scenarios", tags=["scenarios"])


def _envelope(row: dict) -> ScenarioEnvelope:
    return ScenarioEnvelope(
        scenario=Scenario.model_validate(row["payload"]),
        status=row["status"],
        updated_at=row["updated_at"],
    )


@router.get("", response_model=list[ScenarioEnvelope])
async def list_scenarios(request: Request, status: str | None = None) -> list[ScenarioEnvelope]:
    rows = await request.app.state.api_store.list_scenarios(status)
    return [_envelope(r) for r in rows]


@router.post("", response_model=ScenarioEnvelope, status_code=201)
async def create_scenario(request: Request, scenario: Scenario) -> ScenarioEnvelope:
    api_store = request.app.state.api_store
    scenario = _reset_review(scenario, status="pending")
    created = await api_store.upsert_scenario(scenario, create_only=True)
    if not created:
        raise HTTPException(
            status_code=409, detail=f"scenario {scenario.scenario_id!r} already exists"
        )
    return _envelope(await api_store.get_scenario(scenario.scenario_id))


@router.get("/{scenario_id}", response_model=ScenarioEnvelope)
async def get_scenario(request: Request, scenario_id: str) -> ScenarioEnvelope:
    row = await request.app.state.api_store.get_scenario(scenario_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"scenario {scenario_id!r} not found")
    return _envelope(row)


@router.put("/{scenario_id}", response_model=ScenarioEnvelope)
async def update_scenario(
    request: Request, scenario_id: str, scenario: Scenario
) -> ScenarioEnvelope:
    if scenario.scenario_id != scenario_id:
        raise HTTPException(status_code=422, detail="scenario_id mismatch between path and body")
    api_store = request.app.state.api_store
    if await api_store.get_scenario(scenario_id) is None:
        raise HTTPException(status_code=404, detail=f"scenario {scenario_id!r} not found")
    scenario = _reset_review(scenario, status="needs_edit")
    await api_store.upsert_scenario(scenario)
    return _envelope(await api_store.get_scenario(scenario_id))


@router.delete("/{scenario_id}", status_code=204)
async def delete_scenario(request: Request, scenario_id: str) -> Response:
    deleted = await request.app.state.api_store.delete_scenario(scenario_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"scenario {scenario_id!r} not found")
    return Response(status_code=204)


@router.post("/{scenario_id}/review", response_model=ScenarioEnvelope)
async def review_scenario(
    request: Request, scenario_id: str, body: ReviewRequest
) -> ScenarioEnvelope:
    """approve → ``approved``, discard → ``rejected`` — the
    ``scenario_gen.mark_reviewed`` semantics, persisted (see api.db_ext)."""
    api_store = request.app.state.api_store
    current = await api_store.get_scenario(scenario_id)
    if current is None:
        raise HTTPException(status_code=404, detail=f"scenario {scenario_id!r} not found")

    scenario = Scenario.model_validate(current["payload"])
    if body.action == "approve" and is_typed_evidence_candidate(scenario):
        report = approval_validation_report(scenario)
        if not report.ok:
            await api_store.mark_scenario_needs_edit(
                scenario_id,
                reviewer=body.reviewer,
                comments=body.comments,
            )
            raise HTTPException(
                status_code=422,
                detail=validation_detail(
                    {scenario_id: report},
                    mode="harness_evidence",
                    message="scenario evidence is not eligible for approval",
                ),
            )

    row = await api_store.review_scenario(
        scenario_id,
        approved=body.action == "approve",
        reviewer=body.reviewer,
        comments=body.comments,
    )
    if row is None:
        raise HTTPException(status_code=404, detail=f"scenario {scenario_id!r} not found")
    return _envelope(row)


def _reset_review(scenario: Scenario, *, status: str) -> Scenario:
    """Treat client-authored content as unreviewed and invalidate stale reviews."""

    updated = scenario.model_copy(deep=True)
    updated.review.status = status
    updated.review.reviewer = None
    updated.review.reviewed_at = None
    updated.review.stress_test = None
    updated.review.comments = None
    return updated
