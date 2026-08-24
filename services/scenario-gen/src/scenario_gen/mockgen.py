"""Task 8.6 — mock tool executor generation (spec §6.2).

``draft_mocks`` produces a REVIEWABLE python module source string with pure
functions over the ``ScenarioDB`` plus
a ``build_toolset() -> list[MockTool]`` factory. Mocks are generated once per
use case and **must be reviewed as code in the studio before being trusted**
— a mock bug invalidates every score computed with it.

``compile_mocks`` executes reviewed source in a restricted namespace.

.. warning::
   ``compile_mocks`` runs LLM-generated python. The namespace is restricted
   (no imports, no file/network builtins), but this is a review aid, NOT a
   security sandbox. HUMAN REVIEW OF THE SOURCE IS REQUIRED before a
   generated module is compiled anywhere that matters.
"""

from __future__ import annotations

import builtins
import copy
import logging
from typing import Any

from eval_mocks import MockTool, ScenarioDB
from eval_schemas import ToolDef

from .llm import DEFAULT_BRAIN_MODEL, LLM_TIMEOUT_S, generate_json
from .models import WorkflowGraph

logger = logging.getLogger(__name__)

MOCKGEN_STAGE_MARKER = "STAGE: mock-generation"

_MOCK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "module_source": {
            "type": "string",
            "description": "Complete python module source. No imports.",
        },
    },
    "required": ["rationale", "module_source"],
}

_STYLE_EXAMPLE = """\
def _err(code, message):
    return {"error": {"code": code, "message": message}}


def _get_active_order(db, args):
    order = db.get("orders", args["order_id"])
    if order is None:
        return _err("NOT_FOUND", "no such order")
    return {"order": order}


def _request_helper_rider(db, args):
    order_id = args["order_id"]
    if db.get("orders", order_id) is None:
        return _err("NOT_FOUND", "no such order")
    db.set_field("orders", order_id, "helper_requested", True)
    return {"helper_requested": True}


def build_toolset():
    return [
        MockTool(
            name="get_active_order",
            description="Look up a rider's active order.",
            parameters_schema={
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
            fn=_get_active_order,
            writes=False,
        ),
        MockTool(
            name="request_helper_rider",
            description="Request a helper rider for an active order.",
            parameters_schema={
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
            fn=_request_helper_rider,
            writes=True,
            requires_auth_tier=1,
        ),
    ]
"""


class MockCompileError(RuntimeError):
    """The mock module source did not compile or lacks ``build_toolset``."""


async def draft_mocks(
    client: Any,
    tools: list[ToolDef],
    workflow_graph: WorkflowGraph,
    *,
    model: str = DEFAULT_BRAIN_MODEL,
    timeout_s: float = LLM_TIMEOUT_S,
) -> str:
    """Generate a reviewable mock module source string (NOT yet trusted)."""
    tool_lines = (
        "\n".join(f"- {t.name}: {t.description}\n  parameters: {t.parameters}" for t in tools)
        or "(no tools)"
    )
    wf_lines = (
        "\n".join(f"- {w.name}: {' -> '.join(w.tool_sequence)}" for w in workflow_graph.workflows)
        or "(none)"
    )
    system = (
        f"{MOCKGEN_STAGE_MARKER}\n"
        "You are the mock-executor-generation stage of an evaluation platform. "
        "Write ONE python module implementing a deterministic mock for EVERY declared "
        "tool: a pure function fn(db, args) -> dict over the scenario DB "
        "(shape {collection: {record_id: {field: value}}}). Rules:\n"
        "- Read tools query via db.get(collection, record_id) / db.query(collection, **eq); "
        "write tools mutate via db.set_field / db.insert / db.delete.\n"
        "- Validate domain preconditions and return canonical error objects "
        '{"error": {"code": ..., "message": ...}} for invalid calls.\n'
        "- Auth tools call db.executor.set_auth_level(tier) on success; protected write "
        "tools get requires_auth_tier set.\n"
        "- NO imports, NO I/O, NO randomness, NO timestamps from clocks — fully "
        "deterministic. MockTool is already in scope.\n"
        "- End with build_toolset() returning list[MockTool] covering every tool.\n"
        "Follow this style exactly:\n\n" + _STYLE_EXAMPLE + "\n"
        "Respond with JSON matching the schema, rationale first; module_source is the "
        "complete module text."
    )
    user = f"Declared tools:\n{tool_lines}\n\nWorkflows (tool sequences):\n{wf_lines}"
    parsed = await generate_json(
        client, model=model, system=system, user=user, schema=_MOCK_SCHEMA, timeout_s=timeout_s
    )
    return str(parsed.get("module_source", ""))


#: Builtins exposed to generated mock modules — enough for pure data logic,
#: nothing that touches files, network, imports or attribute tricks.
_SAFE_BUILTINS: dict[str, Any] = {
    name: getattr(builtins, name)
    for name in (
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "hasattr", "int", "isinstance",
        "len", "list", "max", "min", "range", "round", "set", "sorted", "str", "sum",
        "tuple", "zip",
        "ValueError", "KeyError", "TypeError", "Exception",
    )
}  # fmt: skip


def compile_mocks(source: str, declared_tools: list[ToolDef] | None = None) -> list[MockTool]:
    """Compile a (HUMAN-REVIEWED) mock module source into a toolset.

    Executes ``source`` with a restricted namespace: ``MockTool``, ``deepcopy``
    and a minimal builtin set. Raises :class:`MockCompileError` on syntax
    errors, execution errors, or a missing/invalid ``build_toolset``.

    When ``declared_tools`` is given, every compiled tool's schema is
    overridden with the declared :class:`ToolDef` parameters of the same name:
    downstream validation always replays against the GENERATED mock's schema,
    so an over-tight invented schema would reject contract-valid expected
    calls. The declared contract is authoritative; tools without a matching
    declaration keep their generated schema.
    """
    namespace: dict[str, Any] = {
        "__builtins__": dict(_SAFE_BUILTINS),
        "MockTool": MockTool,
        "deepcopy": copy.deepcopy,
    }
    try:
        exec(compile(source, "<generated-mocks>", "exec"), namespace)  # noqa: S102
    except Exception as exc:
        raise MockCompileError(f"mock module failed to execute: {exc}") from exc
    factory = namespace.get("build_toolset")
    if not callable(factory):
        raise MockCompileError("mock module does not define build_toolset()")
    try:
        toolset = factory()
    except Exception as exc:
        raise MockCompileError(f"build_toolset() raised: {exc}") from exc
    if not isinstance(toolset, list) or not all(isinstance(t, MockTool) for t in toolset):
        raise MockCompileError("build_toolset() must return list[MockTool]")
    return _reconcile_schemas(toolset, declared_tools or [])


def _reconcile_schemas(toolset: list[MockTool], declared_tools: list[ToolDef]) -> list[MockTool]:
    """Override generated schemas with the declared contract, per tool name.

    The drafted mock may invent extra required fields its ``ToolDef`` never
    declared; since executor validation uses the generated schema, such drift
    turns contract-valid expected calls into ``schema_invalid`` and burns
    every generation attempt. Mirrors ``build_placeholder_toolset``, which
    already copies ``ToolDef.parameters`` verbatim.
    """
    if not declared_tools:
        return toolset
    declared = {
        t.name: dict(t.parameters) if t.parameters else {"type": "object"} for t in declared_tools
    }
    for tool in toolset:
        schema = declared.get(tool.name)
        if schema is None or schema == tool.parameters_schema:
            continue
        logger.info(
            "mockgen: overriding generated parameters_schema for %r with the declared "
            "ToolDef parameters",
            tool.name,
        )
        tool.parameters_schema = schema
    return toolset


def build_placeholder_toolset(tools: list[ToolDef]) -> list[MockTool]:
    """Placeholder mocks for pre-mock validation (adversarial violation check).

    Every tool records its invocation into a ``_calls`` collection, so ANY
    executed call perturbs the canonical DB hash — which is exactly the
    property the violation check needs (achievable-but-detectable) before the
    real reviewed mocks exist.
    """

    def _make_fn(tool_name: str):
        def fn(db: ScenarioDB, args: dict[str, Any]) -> dict[str, Any]:
            ordinal = len(db.data.get("_calls", {}))
            db.insert("_calls", f"{tool_name}-{ordinal}", {"tool": tool_name, "args": dict(args)})
            return {"ok": True, "tool": tool_name}

        return fn

    return [
        MockTool(
            name=t.name,
            description=t.description,
            parameters_schema=dict(t.parameters) if t.parameters else {"type": "object"},
            fn=_make_fn(t.name),
            writes=True,
        )
        for t in tools
    ]
