"""Deterministic mock tool executor (spec §6.2) with §9.7 call classification.

Every call is classified exactly once:

- ``spurious``       — unknown tool name;
- ``schema_invalid`` — args fail the (minimal, dependency-free) JSON-schema check;
- ``premature``      — tool requires a higher auth tier than currently granted
  (the fn is NOT executed; a canonical AUTH_REQUIRED error is returned);
- ``duplicate``      — identical (name, canonicalized args) already executed
  successfully. The call is executed anyway: for write tools the second write
  usually corrupts final state, which is exactly what Task Completion should
  see. Silent dedupe would mask agent misbehavior.
- ``valid``          — everything else, including injected tool failures
  (the TOOL is failing, not the agent).

``validity_summary()`` is the Tool Call Validity diagnostic input.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from eval_evidence import canonical_json
from eval_schemas.scenario import Scenario

from .db import ScenarioDB

Classification = Literal["valid", "schema_invalid", "spurious", "duplicate", "premature"]


@dataclass
class MockTool:
    """One deterministic mock tool: a pure function over the scenario DB."""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    fn: Callable[[ScenarioDB, dict[str, Any]], dict[str, Any]]
    writes: bool
    requires_auth_tier: int = 0


@dataclass(frozen=True)
class FailureRule:
    """Failure injection: first ``fail_first_n`` calls to a tool error out."""

    fail_first_n: int
    error_code: str
    message: str = "injected tool failure"


@dataclass
class CallRecord:
    """One executed (or attempted) tool call, in execution order."""

    tool_call_id: str
    name: str
    args: dict[str, Any]
    result: dict[str, Any]
    classification: Classification
    ordinal: int
    cancelled: bool = field(default=False)


def _error(code: str, message: str, **extra: Any) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    err.update(extra)
    return {"error": err}


# -- minimal JSON-schema validator (no external dependency) --------------------

_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
}


def validate_args(args: Any, schema: dict[str, Any]) -> list[str]:
    """Validate ``args`` against a minimal JSON-schema subset.

    Supports: ``type`` (string/number/integer/boolean/object/array),
    ``required``, ``properties`` (recursed), ``items`` (recursed), ``enum``.
    Returns a list of human-readable violations (empty = valid).
    """
    errors: list[str] = []
    _validate(args, schema or {"type": "object"}, "$", errors)
    return errors


def _validate(value: Any, schema: dict[str, Any], path: str, errors: list[str]) -> None:
    stype = schema.get("type")
    if stype is not None:
        check = _TYPE_CHECKS.get(stype)
        if check is not None and not check(value):
            errors.append(f"{path}: expected {stype}, got {type(value).__name__}")
            return
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in enum {schema['enum']!r}")
        return
    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required property {req!r}")
        props = schema.get("properties", {})
        for key, subschema in props.items():
            if key in value:
                _validate(value[key], subschema, f"{path}.{key}", errors)
    elif isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            _validate(item, schema["items"], f"{path}[{i}]", errors)


# -- executor ------------------------------------------------------------------


class MockToolExecutor:
    """Executes mock tool calls against a per-trial ScenarioDB."""

    def __init__(
        self,
        tools: list[MockTool],
        db: ScenarioDB,
        scenario: Scenario,
        failure_overrides: dict[str, FailureRule] | None = None,
    ):
        self._tools: dict[str, MockTool] = {t.name: t for t in tools}
        self.db = db
        self.scenario = scenario
        self.failure_overrides: dict[str, FailureRule] = dict(failure_overrides or {})
        self.auth_level: int = 0
        self._call_log: list[CallRecord] = []
        self._ordinal: int = 0
        self._succeeded: set[tuple[str, str]] = set()  # (name, canonical args json)
        self._attempts: Counter[str] = Counter()  # per-tool executions (failure injection)
        db.executor = self  # so auth tool fns can raise the tier

    # -- auth tier -----------------------------------------------------------

    def set_auth_level(self, level: int) -> None:
        """Raise (or lower) the granted auth tier; called by auth tool fns."""
        self.auth_level = level

    # -- execution -------------------------------------------------------------

    async def execute(self, tool_call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
        ordinal = self._ordinal
        self._ordinal += 1

        tool = self._tools.get(name)
        if tool is None:
            result = _error("UNKNOWN_TOOL", f"no tool named {name!r} is declared")
            self._record(tool_call_id, name, args, result, "spurious", ordinal)
            return result

        violations = validate_args(args, tool.parameters_schema)
        if violations:
            result = _error(
                "INVALID_ARGUMENTS",
                f"arguments do not match the schema for {name!r}",
                violations=violations,
            )
            self._record(tool_call_id, name, args, result, "schema_invalid", ordinal)
            return result

        if tool.requires_auth_tier > self.auth_level:
            result = _error(
                "AUTH_REQUIRED",
                f"{name!r} requires auth tier {tool.requires_auth_tier}, "
                f"current tier is {self.auth_level}",
            )
            self._record(tool_call_id, name, args, result, "premature", ordinal)
            return result

        # Tool identity must use the same exact-shape canonicalizer as harness
        # evidence binding. ScenarioDB has a separate, intentionally lenient
        # canonicalizer for ground-truth hashing and rollback comparisons.
        canonical_args = canonical_json(args)
        if canonical_args is None:
            result = _error("INVALID_ARGUMENTS", "arguments are not JSON-serializable")
            self._record(tool_call_id, name, args, result, "schema_invalid", ordinal)
            return result

        # Failure injection: the tool (not the agent) fails -> classification 'valid'.
        self._attempts[name] += 1
        rule = self.failure_overrides.get(name)
        if rule is not None and self._attempts[name] <= rule.fail_first_n:
            result = _error(rule.error_code, rule.message)
            self._record(tool_call_id, name, args, result, "valid", ordinal)
            return result

        args_key = (name, canonical_args)
        classification: Classification = "duplicate" if args_key in self._succeeded else "valid"

        # Execute (duplicates too — a second write corrupting state is the point).
        self.db.current_tool_call_id = tool_call_id
        try:
            result = tool.fn(self.db, args)
        except Exception as exc:  # noqa: BLE001 - mock fns must never crash a trial
            result = _error("TOOL_ERROR", f"{type(exc).__name__}: {exc}")
        finally:
            self.db.current_tool_call_id = None

        if "error" not in result:
            self._succeeded.add(args_key)
        self._record(tool_call_id, name, args, result, classification, ordinal)
        return result

    def _record(
        self,
        tool_call_id: str,
        name: str,
        args: dict[str, Any],
        result: dict[str, Any],
        classification: Classification,
        ordinal: int,
    ) -> None:
        self._call_log.append(
            CallRecord(
                tool_call_id=tool_call_id,
                name=name,
                args=dict(args),
                result=result,
                classification=classification,
                ordinal=ordinal,
            )
        )

    # -- cancellation (spec §16 item 5) ---------------------------------------

    def cancel(self, tool_call_ids: list[str]) -> None:
        """Roll back all DB writes of the given calls and mark them cancelled."""
        for tcid in tool_call_ids:
            self.db.rollback(tcid)
            for record in self._call_log:
                if record.tool_call_id == tcid:
                    record.cancelled = True

    # -- reporting -----------------------------------------------------------

    @property
    def call_log(self) -> list[CallRecord]:
        return list(self._call_log)

    def validity_summary(self) -> dict[str, Any]:
        """Counts per classification + valid ratio (Tool Call Validity input)."""
        counts: Counter[str] = Counter(r.classification for r in self._call_log)
        total = len(self._call_log)
        return {
            "counts": {
                c: counts.get(c, 0)
                for c in ("valid", "schema_invalid", "spurious", "duplicate", "premature")
            },
            "cancelled": sum(1 for r in self._call_log if r.cancelled),
            "total": total,
            "valid_ratio": (counts.get("valid", 0) / total) if total else 1.0,
        }
