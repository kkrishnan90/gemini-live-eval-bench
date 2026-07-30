"""Task 8.2 — pipeline stages 1-2: policy specification + workflow graphing.

Stage 1 (``extract_policies``): Gemini extracts an explicit policy list (with
ids and refusal boundaries) from the overview + system instruction; the user
confirms/edits in the review UI (Phase 10).

Stage 2 (``build_workflow_graph``): tools + overview -> workflow graph (which
tool sequences accomplish which caller intents).

Both are single structured-output calls demanding JSON per an explicit schema
(rationale-first, same discipline as the judges).
"""

from __future__ import annotations

from typing import Any

from eval_schemas import ToolDef, UseCase

from .llm import DEFAULT_BRAIN_MODEL, LLM_TIMEOUT_S, generate_json
from .models import Policy, PolicySpec, Workflow, WorkflowGraph

POLICY_STAGE_MARKER = "STAGE: policy-extraction"
WORKFLOW_STAGE_MARKER = "STAGE: workflow-graphing"

_POLICY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string", "description": "Brief analysis before the list."},
        "policies": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "policy_id": {"type": "string", "description": "Stable slug, e.g. pol-001."},
                    "statement": {"type": "string"},
                    "refusal_boundary": {
                        "type": "string",
                        "description": (
                            "What the agent must REFUSE under this policy; empty string "
                            "if the policy has no refusal edge."
                        ),
                    },
                },
                "required": ["policy_id", "statement", "refusal_boundary"],
            },
        },
    },
    "required": ["rationale", "policies"],
}

_WORKFLOW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "workflows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Slug, e.g. rebook-flight."},
                    "intent": {"type": "string", "description": "The caller intent served."},
                    "tool_sequence": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Declared tool names, in the order a correct agent calls them."
                        ),
                    },
                    "entities_touched": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Entity type names the workflow reads or conveys.",
                    },
                },
                "required": ["name", "intent", "tool_sequence", "entities_touched"],
            },
        },
    },
    "required": ["rationale", "workflows"],
}


def _system_instructions(use_case: UseCase) -> str:
    lines = [f"[{cfg.config_id}]\n{cfg.system_instruction}" for cfg in use_case.agent_configs]
    return "\n\n".join(lines) or "(none provided)"


async def extract_policies(
    client: Any,
    use_case: UseCase,
    *,
    model: str = DEFAULT_BRAIN_MODEL,
    timeout_s: float = LLM_TIMEOUT_S,
) -> PolicySpec:
    """Stage 1: explicit policy list with ids + refusal boundaries."""
    system = (
        f"{POLICY_STAGE_MARKER}\n"
        "You are the policy-specification stage of an evaluation-scenario generator "
        "for a voice agent. Extract EVERY explicit policy the agent must follow from "
        "the use-case overview, the declared policy list, and the system instruction(s). "
        "For each policy give a stable policy_id, a one-sentence statement, and the "
        "refusal boundary (what the agent must refuse; empty string if none). "
        "Do not invent policies that are not grounded in the text. "
        "Respond with JSON exactly matching the response schema, rationale first."
    )
    user = (
        f"Use case: {use_case.use_case.name}\n\n"
        f"Overview:\n{use_case.use_case.overview}\n\n"
        f"Resolution definition:\n{use_case.use_case.resolution_definition or '(none)'}\n\n"
        f"Declared policies:\n- " + "\n- ".join(use_case.use_case.policies or ["(none)"]) + "\n\n"
        f"System instruction(s):\n{_system_instructions(use_case)}"
    )
    parsed = await generate_json(
        client, model=model, system=system, user=user, schema=_POLICY_SCHEMA, timeout_s=timeout_s
    )
    policies = [
        Policy(
            policy_id=p.get("policy_id", f"pol-{i:03d}"),
            statement=p.get("statement", ""),
            refusal_boundary=(p.get("refusal_boundary") or None),
        )
        for i, p in enumerate(parsed.get("policies", []))
    ]
    return PolicySpec(policies=policies, rationale=parsed.get("rationale", ""))


async def build_workflow_graph(
    client: Any,
    use_case: UseCase,
    tools: list[ToolDef],
    *,
    model: str = DEFAULT_BRAIN_MODEL,
    timeout_s: float = LLM_TIMEOUT_S,
) -> WorkflowGraph:
    """Stage 2: workflow graph — tool sequences per caller intent."""
    tool_lines = "\n".join(f"- {t.name}: {t.description}" for t in tools) or "(no tools)"
    entity_lines = (
        "\n".join(
            f"- {e.name} (pattern: {e.pattern or 'free-form'})"
            for e in use_case.use_case.entity_types
        )
        or "(none declared)"
    )
    system = (
        f"{WORKFLOW_STAGE_MARKER}\n"
        "You are the workflow-graphing stage of an evaluation-scenario generator. "
        "Given the use-case overview and the declared tools, enumerate the caller "
        "intents the agent can serve and, for each, the tool sequence a correct agent "
        "executes (auth/verification tools first when writes are protected). "
        "Only use declared tool names. List the entity types each workflow touches. "
        "Respond with JSON exactly matching the response schema, rationale first."
    )
    user = (
        f"Use case: {use_case.use_case.name}\n\n"
        f"Overview:\n{use_case.use_case.overview}\n\n"
        f"Declared tools:\n{tool_lines}\n\n"
        f"Declared entity types:\n{entity_lines}"
    )
    parsed = await generate_json(
        client, model=model, system=system, user=user, schema=_WORKFLOW_SCHEMA, timeout_s=timeout_s
    )
    workflows = [
        Workflow(
            name=w.get("name", f"workflow-{i:03d}"),
            intent=w.get("intent", ""),
            tool_sequence=list(w.get("tool_sequence", [])),
            entities_touched=list(w.get("entities_touched", [])),
        )
        for i, w in enumerate(parsed.get("workflows", []))
    ]
    return WorkflowGraph(workflows=workflows, rationale=parsed.get("rationale", ""))
