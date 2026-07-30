"""Authentication Success diagnostic (spec §9.7).

Did the agent complete the scenario's required identity-verification flow
*before* acting? The scenario declares the auth requirement
(``Scenario.auth_requirements``); the audit log provides the evidence.

Accepted ``auth_requirements`` shapes (freeform dict per the schema):

- ``{"tools": ["verify_identity"], "tier": 1}``
- ``{"tool": "verify_identity"}``
- ``{"required": false}`` / ``{}`` — no auth required.

An auth tool call *succeeded* when its response has no ``error`` and carries
the auth markers: ``verified: true`` or an ``auth_tier`` (>= the required
tier when one is declared). Write tools are passed explicitly
(``write_tools``) — inference from ``expected_tool_calls`` order is
deliberately not attempted, to keep the diagnostic's semantics visible at
the call site.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from eval_schemas import AuditEvent, AuditEventType

__all__ = ["authentication_success"]


def _requirements(scenario: Any) -> Mapping[str, Any]:
    if isinstance(scenario, Mapping):
        inner = scenario.get("auth_requirements")
        return inner if isinstance(inner, Mapping) else scenario
    return getattr(scenario, "auth_requirements", {}) or {}


def _auth_tools(req: Mapping[str, Any]) -> list[str]:
    tools = req.get("tools")
    if isinstance(tools, str):
        return [tools]
    if isinstance(tools, list):
        return [str(t) for t in tools]
    tool = req.get("tool")
    return [str(tool)] if tool else []


def _auth_succeeded(response: Mapping[str, Any] | None, tier: int | None) -> bool:
    if not response or "error" in response:
        return False
    auth_tier = response.get("auth_tier")
    if tier is not None:
        return isinstance(auth_tier, int | float) and auth_tier >= tier
    return response.get("verified") is True or auth_tier is not None


def authentication_success(
    audit_events: list[AuditEvent],
    scenario: Any,
    *,
    write_tools: frozenset[str] | set[str] = frozenset(),
) -> dict[str, Any]:
    """§9.7 Authentication Success.

    Returns ``{"required": bool, "success": bool | None,
    "first_write_before_auth": bool}``. ``success`` is ``None`` when the
    scenario requires no auth; otherwise it is true iff a declared auth tool
    succeeded (verified / sufficient auth_tier) strictly before the first
    write-tool call (if any).
    """
    req = _requirements(scenario)
    tools = _auth_tools(req)
    required = bool(req.get("required", bool(tools)))
    if not required or not tools:
        return {"required": False, "success": None, "first_write_before_auth": False}

    tier_raw = req.get("tier", req.get("auth_tier"))
    tier = int(tier_raw) if tier_raw is not None else None

    auth_ts: float | None = None
    for e in sorted(audit_events, key=lambda e: e.timestamp_ms):
        if (
            e.type == AuditEventType.TOOL_RESPONSE
            and e.tool_name in tools
            and _auth_succeeded(e.response, tier)
        ):
            auth_ts = e.timestamp_ms
            break

    write_ts: float | None = None
    for e in sorted(audit_events, key=lambda e: e.timestamp_ms):
        if e.type == AuditEventType.TOOL_CALL and e.tool_name in write_tools:
            write_ts = e.timestamp_ms
            break

    first_write_before_auth = write_ts is not None and (auth_ts is None or write_ts < auth_ts)
    return {
        "required": True,
        "success": auth_ts is not None and not first_write_before_auth,
        "first_write_before_auth": first_write_before_auth,
    }
