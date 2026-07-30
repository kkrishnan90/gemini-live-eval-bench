"""Tool Call Validity (5.4): executor-summary normalization + audit fallback."""

from pathlib import Path

from eval_metrics import load_audit_events, tool_call_validity
from eval_schemas import AuditEvent

FIXTURES = Path(__file__).parent / "fixtures"

# Executor validity_summary of live-trial-5 (from its trial_result.json).
LIVE_EXECUTOR_SUMMARY = {
    "counts": {"valid": 3, "schema_invalid": 0, "spurious": 0, "duplicate": 0, "premature": 0},
    "cancelled": 0,
    "total": 3,
    "valid_ratio": 1.0,
}


def _call(ts, name, tcid, args):
    return AuditEvent.model_validate(
        {
            "timestamp_ms": ts,
            "type": "tool_call",
            "tool_name": name,
            "tool_call_id": tcid,
            "arguments": args,
        }
    )


def _resp(ts, name, tcid, response):
    return AuditEvent.model_validate(
        {
            "timestamp_ms": ts,
            "type": "tool_response",
            "tool_name": name,
            "tool_call_id": tcid,
            "response": response,
        }
    )


def test_executor_summary_is_normalized():
    result = tool_call_validity([], {"counts": {"valid": 2, "premature": 1}, "cancelled": 1})
    assert result["counts"] == {
        "valid": 2,
        "schema_invalid": 0,
        "spurious": 0,
        "duplicate": 0,
        "premature": 1,
    }
    assert result["total"] == 3
    assert result["cancelled"] == 1
    assert result["valid_ratio"] == 2 / 3
    assert result["source"] == "executor"


def test_audit_fallback_classifies_every_error_code():
    events = [
        # spurious: unknown tool
        _call(100, "take_photo", "a", {}),
        _resp(110, "take_photo", "a", {"error": {"code": "UNKNOWN_TOOL", "message": "x"}}),
        # premature: auth required
        _call(200, "rebook", "b", {"code": "Q1"}),
        _resp(210, "rebook", "b", {"error": {"code": "AUTH_REQUIRED", "message": "x"}}),
        # schema_invalid
        _call(300, "rebook", "c", {"bad": 1}),
        _resp(310, "rebook", "c", {"error": {"code": "INVALID_ARGUMENTS", "violations": []}}),
        # valid
        _call(400, "rebook", "d", {"code": "Q1"}),
        _resp(410, "rebook", "d", {"rebooked": True}),
        # duplicate: identical name+args after the success above
        _call(500, "rebook", "e", {"code": "Q1"}),
        _resp(510, "rebook", "e", {"rebooked": True}),
        # valid: injected tool failure (the tool fails, not the agent)
        _call(600, "send_email", "f", {"to": "x"}),
        _resp(610, "send_email", "f", {"error": {"code": "SMTP_DOWN", "message": "x"}}),
    ]
    result = tool_call_validity(events)
    assert result["counts"] == {
        "valid": 2,
        "schema_invalid": 1,
        "spurious": 1,
        "duplicate": 1,
        "premature": 1,
    }
    assert result["total"] == 6
    assert result["valid_ratio"] == 2 / 6
    assert result["source"] == "audit"


def test_premature_retry_after_auth_is_not_duplicate():
    # The AUTH_REQUIRED attempt never succeeded, so the later identical
    # (name, args) call is a legitimate retry -> valid, not duplicate.
    events = [
        _call(100, "rebook", "a", {"code": "Q1"}),
        _resp(110, "rebook", "a", {"error": {"code": "AUTH_REQUIRED"}}),
        _call(200, "rebook", "b", {"code": "Q1"}),
        _resp(210, "rebook", "b", {"rebooked": True}),
    ]
    counts = tool_call_validity(events)["counts"]
    assert counts["premature"] == 1
    assert counts["valid"] == 1
    assert counts["duplicate"] == 0


def test_empty_audit_log():
    result = tool_call_validity([])
    assert result["total"] == 0
    assert result["valid_ratio"] == 1.0


def test_both_paths_agree_on_live_trial_fixture():
    """Replay-from-artifacts must reproduce the executor's live summary."""
    audit = load_audit_events(FIXTURES / "live_trial" / "audit_log.jsonl")
    from_audit = tool_call_validity(audit)
    from_executor = tool_call_validity(audit, LIVE_EXECUTOR_SUMMARY)
    assert from_audit.pop("source") == "audit"
    assert from_executor.pop("source") == "executor"
    assert from_audit == from_executor
