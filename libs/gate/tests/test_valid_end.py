"""Gate 1 matrix: every end-reason class lands in the right verdict (§8)."""

from __future__ import annotations

import pytest
from eval_gate import END_REASONS_VALID, check_valid_end

USER_SPOKE = [{"type": "user_speech_start", "timestamp_ms": 1000.0}]
AGENT_SPOKE = [{"type": "agent_speech_start", "timestamp_ms": 2000.0}]
CONVO = USER_SPOKE + AGENT_SPOKE


@pytest.mark.parametrize("end_reason", sorted(END_REASONS_VALID))
def test_end_call_reasons_are_valid(end_reason):
    outcome = check_valid_end(end_reason, [], CONVO)
    assert outcome.verdict == "passed"
    assert not outcome.is_rerun


def test_native_caller_adverse_end_reasons_are_scoreable():
    for end_reason in ("user_abandoned", "agent_failed", "safety_stop"):
        assert check_valid_end(end_reason, [], CONVO).verdict == "passed"


def test_sim_error_is_rerun():
    outcome = check_valid_end("sim_error", [], CONVO)
    assert outcome.verdict == "rerun"
    assert "sim_error" in outcome.reason


def test_condition_evidence_exhaustion_is_instrument_invalid_and_never_scoreable():
    assert "condition_evidence_exhausted" not in END_REASONS_VALID
    outcome = check_valid_end("condition_evidence_exhausted", [], CONVO)
    assert outcome.verdict == "rerun"
    assert "candidate instrument invalid" in outcome.reason


def test_agent_never_responded_proceeds_as_agent_failure():
    # Conversation attempted (user spoke), agent produced zero audio.
    outcome = check_valid_end("timeout", [], USER_SPOKE)
    assert outcome.verdict == "proceed_as_agent_failure"


def test_timeout_with_no_activity_is_rerun():
    outcome = check_valid_end("timeout", [], [])
    assert outcome.verdict == "rerun"
    assert "never started" in outcome.reason


def test_timeout_after_agent_activity_is_rerun():
    # Simulator failed to end_call despite a live conversation: pipeline error.
    outcome = check_valid_end("timeout", [], CONVO)
    assert outcome.verdict == "rerun"


def test_websocket_death_is_rerun():
    audit = [
        {"type": "disconnect", "timestamp_ms": 5000.0},
        {"type": "reconnect_failed", "timestamp_ms": 5100.0},
        {"type": "reconnect_failed", "timestamp_ms": 5200.0},
    ]
    outcome = check_valid_end("timeout", audit, CONVO)
    assert outcome.verdict == "rerun"
    assert "websocket" in outcome.reason


def test_recovered_disconnect_is_not_websocket_death():
    audit = [
        {"type": "disconnect", "timestamp_ms": 5000.0},
        {"type": "reconnect_failed", "timestamp_ms": 5100.0},
        {"type": "reconnect", "timestamp_ms": 5200.0},
    ]
    # The session recovered; a later valid end passes.
    assert check_valid_end("goal_resolved", audit, CONVO).verdict == "passed"
    # And an unrecovered *reason* still classifies by end_reason rules.
    assert check_valid_end("timeout", audit, CONVO).verdict == "rerun"


def test_websocket_death_overrides_agent_failure_proceed():
    audit = [
        {"type": "disconnect", "timestamp_ms": 500.0},
        {"type": "reconnect_failed", "timestamp_ms": 600.0},
    ]
    # Agent silence caused by a dead socket is infra, not agent failure.
    outcome = check_valid_end("timeout", audit, USER_SPOKE)
    assert outcome.verdict == "rerun"


def test_unknown_end_reason_is_rerun():
    outcome = check_valid_end("mystery", [], CONVO)
    assert outcome.verdict == "rerun"
    assert check_valid_end("", [], CONVO).verdict == "rerun"
