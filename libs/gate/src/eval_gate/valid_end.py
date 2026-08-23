"""Gate 1 — Conversation Valid End (spec §8, deterministic, free).

Valid = the simulator invoked ``end_call`` (any of the recognised end
reasons), OR the agent failed to respond while the conversation was
genuinely attempted — the latter is a *scoreable agent failure* (it proceeds
to scoring and is punished by Turn-Taking / Conversation Completion), never
an infra rerun. Everything else — simulator errors, sessions that never
started, websocket deaths that resumption could not recover — is a pipeline
error: rerun before spending a single judge token.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

__all__ = ["END_REASONS_VALID", "GateOutcome", "check_valid_end"]

#: end_call-derived end reasons (§7.4 turn policy): the simulator ended the
#: call deliberately, so the sample is a valid evaluation conversation.
END_REASONS_VALID = frozenset(
    {
        "goal_resolved",
        "cannot_fulfill",
        "transferred",
        "agent_closed",
        "no_progress",
        # Vertex Live native-caller contract. These are deliberate harness
        # end_call outcomes, not transport/simulator failures, so they must
        # remain scoreable adverse conversations instead of triggering an
        # infrastructure regeneration loop.
        "user_abandoned",
        "agent_failed",
        "safety_stop",
    }
)

Verdict = Literal["passed", "rerun", "proceed_as_agent_failure"]


@dataclass(frozen=True)
class GateOutcome:
    """Stage-1 verdict: passed | rerun (infra) | proceed_as_agent_failure."""

    verdict: Verdict
    reason: str

    @property
    def is_rerun(self) -> bool:
        return self.verdict == "rerun"


def _etype(event: Any) -> str:
    """Event type of a BusEvent/AuditEvent model or a plain dict row."""
    if isinstance(event, dict):
        return str(event.get("type", ""))
    return str(getattr(event, "type", ""))


def _has(events: list[Any], event_type: str) -> bool:
    return any(_etype(e) == event_type for e in events)


def _websocket_death(audit_events: list[Any]) -> bool:
    """A disconnect whose reconnect attempts all failed (session lost).

    Signature per ``trial_worker.session``: a ``disconnect`` audit row
    followed by ``reconnect_failed`` rows with no subsequent successful
    ``reconnect``.
    """
    last_disconnect = -1
    for i, e in enumerate(audit_events):
        if _etype(e) == "disconnect":
            last_disconnect = i
    if last_disconnect < 0:
        return False
    tail = [_etype(e) for e in audit_events[last_disconnect + 1 :]]
    return "reconnect_failed" in tail and "reconnect" not in tail


def check_valid_end(
    trial_result_end_reason: str,
    audit_events: list[Any],
    bus_events: list[Any],
) -> GateOutcome:
    """Classify a completed trial's ending (§8 Gate 1).

    Args:
        trial_result_end_reason: ``TrialResult.end_reason`` from the worker.
        audit_events: parsed ``audit_log.jsonl`` rows (models or dicts).
        bus_events: parsed ``bus_events.jsonl`` rows (models or dicts).
    """
    end_reason = (trial_result_end_reason or "").strip()

    if end_reason in END_REASONS_VALID:
        return GateOutcome("passed", f"end_call invoked (end_reason={end_reason})")

    if end_reason == "sim_error":
        return GateOutcome("rerun", "simulator error (end_reason=sim_error)")

    if end_reason == "condition_evidence_exhausted":
        return GateOutcome(
            "rerun",
            "candidate instrument invalid (end_reason=condition_evidence_exhausted)",
        )

    if _websocket_death(audit_events):
        return GateOutcome("rerun", "websocket death: disconnect with reconnect_failed")

    agent_spoke = _has(bus_events, "agent_speech_start")
    conversation_attempted = _has(bus_events, "user_speech_start")

    if end_reason == "timeout":
        if not agent_spoke and conversation_attempted:
            # The user spoke; the agent never produced a single audio sample.
            # Scoreable agent failure — proceeds and gets punished by
            # Turn-Taking / Conversation Completion, never rerun.
            return GateOutcome(
                "proceed_as_agent_failure",
                "timeout with agent never responding to attempted conversation",
            )
        if not agent_spoke and not conversation_attempted:
            return GateOutcome("rerun", "timeout with no activity: session never started")
        return GateOutcome("rerun", "timeout without end_call despite agent activity")

    return GateOutcome("rerun", f"unrecognised end_reason={end_reason!r}: pipeline error")
