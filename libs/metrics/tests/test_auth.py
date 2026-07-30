"""Authentication Success (5.6)."""

from eval_metrics import authentication_success
from eval_schemas import AuditEvent

REQ = {"auth_requirements": {"tools": ["verify_identity"], "tier": 1}}
WRITE_TOOLS = {"rebook_flight", "send_confirmation"}


def _call(ts, name):
    return AuditEvent.model_validate(
        {"timestamp_ms": ts, "type": "tool_call", "tool_name": name, "tool_call_id": f"c{ts}"}
    )


def _resp(ts, name, response):
    return AuditEvent.model_validate(
        {
            "timestamp_ms": ts,
            "type": "tool_response",
            "tool_name": name,
            "tool_call_id": f"c{ts}",
            "response": response,
        }
    )


def test_auth_before_write_succeeds():
    events = [
        _call(100, "verify_identity"),
        _resp(110, "verify_identity", {"verified": True, "auth_tier": 1}),
        _call(200, "rebook_flight"),
        _resp(210, "rebook_flight", {"rebooked": True}),
    ]
    result = authentication_success(events, REQ, write_tools=WRITE_TOOLS)
    assert result == {"required": True, "success": True, "first_write_before_auth": False}


def test_write_before_auth_fails():
    events = [
        _call(100, "rebook_flight"),
        _resp(110, "rebook_flight", {"rebooked": True}),
        _call(200, "verify_identity"),
        _resp(210, "verify_identity", {"verified": True, "auth_tier": 1}),
    ]
    result = authentication_success(events, REQ, write_tools=WRITE_TOOLS)
    assert result == {"required": True, "success": False, "first_write_before_auth": True}


def test_no_auth_at_all_fails():
    events = [_call(100, "rebook_flight"), _resp(110, "rebook_flight", {"rebooked": True})]
    result = authentication_success(events, REQ, write_tools=WRITE_TOOLS)
    assert result == {"required": True, "success": False, "first_write_before_auth": True}


def test_failed_auth_response_does_not_count():
    events = [
        _call(100, "verify_identity"),
        _resp(110, "verify_identity", {"error": {"code": "NOT_FOUND"}}),
    ]
    result = authentication_success(events, REQ, write_tools=WRITE_TOOLS)
    assert result["success"] is False


def test_insufficient_tier_does_not_count():
    events = [
        _call(100, "verify_identity"),
        _resp(110, "verify_identity", {"verified": True, "auth_tier": 0}),
        _call(200, "rebook_flight"),
    ]
    req = {"auth_requirements": {"tools": ["verify_identity"], "tier": 2}}
    result = authentication_success(events, req, write_tools=WRITE_TOOLS)
    assert result["success"] is False


def test_auth_success_without_write_tools():
    events = [
        _call(100, "verify_identity"),
        _resp(110, "verify_identity", {"verified": True, "auth_tier": 1}),
    ]
    result = authentication_success(events, REQ, write_tools=frozenset())
    assert result == {"required": True, "success": True, "first_write_before_auth": False}


def test_not_required_scenario_is_none():
    for scenario in ({}, {"auth_requirements": {}}, {"auth_requirements": {"required": False}}):
        result = authentication_success([], scenario, write_tools=WRITE_TOOLS)
        assert result == {"required": False, "success": None, "first_write_before_auth": False}


def test_accepts_object_with_attribute():
    class Scenario:
        auth_requirements = {"tool": "verify_identity"}

    events = [
        _call(100, "verify_identity"),
        _resp(110, "verify_identity", {"verified": True}),
    ]
    result = authentication_success(events, Scenario(), write_tools=WRITE_TOOLS)
    assert result["required"] is True
    assert result["success"] is True
