"""Tool Call Validity diagnostic (spec §9.7).

The authoritative classifier is the mock executor
(``eval_mocks.executor.MockToolExecutor.validity_summary``) — when a trial
record carries that summary, this module only *normalizes* it. For
replay-from-artifacts (§12.2 point 5), where only the frozen logs exist, the
same classification is recomputed from audit rows alone:

- ``spurious``       — response error code ``UNKNOWN_TOOL``;
- ``premature``      — response error code ``AUTH_REQUIRED``;
- ``schema_invalid`` — response error code ``INVALID_ARGUMENTS`` or any code
  containing ``VALIDATION``;
- ``duplicate``      — identical (name, canonicalized args) after an earlier
  *successful* (error-free) execution of the same pair;
- ``valid``          — everything else, including injected tool failures
  (the tool is failing, not the agent) and calls with no recorded response
  (no evidence of misbehavior).

The audit path cannot observe executor-side cancellation rollbacks, so its
``cancelled`` count is honestly 0; the ``source`` key ("executor" | "audit")
records which path produced the numbers.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from eval_schemas import AuditEvent, AuditEventType

__all__ = ["CLASSIFICATIONS", "tool_call_validity"]

CLASSIFICATIONS = ("valid", "schema_invalid", "spurious", "duplicate", "premature")


def tool_call_validity(
    audit_events: list[AuditEvent],
    executor_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tool Call Validity (§9.7): counts per classification + valid ratio.

    Prefers the executor's own ``validity_summary`` (normalized); falls back
    to reclassifying from audit tool_call/tool_response rows.
    """
    if executor_summary is not None:
        return _normalize_summary(executor_summary)
    return _classify_from_audit(audit_events)


def _normalize_summary(summary: dict[str, Any]) -> dict[str, Any]:
    raw_counts = summary.get("counts", {})
    counts = {c: int(raw_counts.get(c, 0)) for c in CLASSIFICATIONS}
    total = int(summary.get("total", sum(counts.values())))
    return {
        "counts": counts,
        "cancelled": int(summary.get("cancelled", 0)),
        "total": total,
        "valid_ratio": (counts["valid"] / total) if total else 1.0,
        "source": "executor",
    }


def _canonical_args(args: dict[str, Any] | None) -> str:
    return json.dumps(args or {}, sort_keys=True, separators=(",", ":"), default=str)


def _classify_one(
    name: str,
    args_key: tuple[str, str],
    response: dict[str, Any] | None,
    succeeded: set[tuple[str, str]],
) -> str:
    error = (response or {}).get("error")
    code = str((error or {}).get("code", "")) if isinstance(error, dict) else ""
    if code == "UNKNOWN_TOOL":
        return "spurious"
    if code == "AUTH_REQUIRED":
        return "premature"
    if code == "INVALID_ARGUMENTS" or "VALIDATION" in code:
        return "schema_invalid"
    if args_key in succeeded:
        return "duplicate"
    return "valid"


def _classify_from_audit(audit_events: list[AuditEvent]) -> dict[str, Any]:
    responses: dict[str, dict[str, Any]] = {}
    for e in audit_events:
        if e.type == AuditEventType.TOOL_RESPONSE and e.tool_call_id and e.response is not None:
            responses.setdefault(e.tool_call_id, e.response)  # first response wins

    counts: Counter[str] = Counter()
    succeeded: set[tuple[str, str]] = set()
    total = 0
    for e in sorted(
        (e for e in audit_events if e.type == AuditEventType.TOOL_CALL),
        key=lambda e: e.timestamp_ms,
    ):
        total += 1
        name = e.tool_name or ""
        args_key = (name, _canonical_args(e.arguments))
        response = responses.get(e.tool_call_id or "")
        classification = _classify_one(name, args_key, response, succeeded)
        counts[classification] += 1
        if response is not None and "error" not in response:
            succeeded.add(args_key)

    return {
        "counts": {c: counts.get(c, 0) for c in CLASSIFICATIONS},
        "cancelled": 0,  # not observable from the audit log alone
        "total": total,
        "valid_ratio": (counts.get("valid", 0) / total) if total else 1.0,
        "source": "audit",
    }
