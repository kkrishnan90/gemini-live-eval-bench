"""/agent-configs: server-side AgentConfig store (PUT upsert / GET).

Runs reference configs by id only; the orchestrator's DB-backed
``config_resolver`` reads the full payloads from the ``agent_configs``
table this router writes (see ``api.db_ext`` and ``orchestrator.resolvers``).
"""

from __future__ import annotations

from eval_schemas import AgentConfig
from fastapi import APIRouter, HTTPException, Request

from ..models import AgentConfigEnvelope

router = APIRouter(prefix="/agent-configs", tags=["agent-configs"])


def _envelope(row: dict) -> AgentConfigEnvelope:
    return AgentConfigEnvelope(
        config=AgentConfig.model_validate(row["payload"]),
        updated_at=row["updated_at"],
    )


@router.get("", response_model=list[AgentConfigEnvelope])
async def list_agent_configs(request: Request) -> list[AgentConfigEnvelope]:
    rows = await request.app.state.api_store.list_agent_configs()
    return [_envelope(r) for r in rows]


@router.put("/{config_id}", response_model=AgentConfigEnvelope)
async def put_agent_config(
    request: Request, config_id: str, config: AgentConfig
) -> AgentConfigEnvelope:
    if config.config_id != config_id:
        raise HTTPException(status_code=422, detail="config_id mismatch between path and body")
    api_store = request.app.state.api_store
    await api_store.upsert_agent_config(config)
    return _envelope(await api_store.get_agent_config(config_id))


@router.get("/{config_id}", response_model=AgentConfigEnvelope)
async def get_agent_config(request: Request, config_id: str) -> AgentConfigEnvelope:
    row = await request.app.state.api_store.get_agent_config(config_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"agent config {config_id!r} not found")
    return _envelope(row)
