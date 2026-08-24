"""Event-stream models for the two §7.5 log streams.

Deliberately permissive (``extra="allow"``): Phase 1/2 emitters will add
fields before the schemas catch up, and downstream consumers must not choke
on them. All timestamps are milliseconds on the single audio-bus clock.
"""

from enum import StrEnum
from typing import Any, Literal

from pydantic import Field

from ._base import PermissiveModel

Speaker = Literal["user", "agent"]


class BusEventType(StrEnum):
    """Well-known audio-bus event names (``bus_events.jsonl``).

    Reference vocabulary only — ``BusEvent.type`` is an open ``str`` because
    bus modules emit speaker-qualified names (``agent_speech_start``,
    ``user_speech_end``, …) and new emitters must not require a schema
    release to log.
    """

    AGENT_SPEECH_START = "agent_speech_start"  # first sample actually played
    AGENT_SPEECH_END = "agent_speech_end"  # last sample played (duration_ms, starved_ms)
    USER_SPEECH_START = "user_speech_start"  # first paced chunk sent uphill
    USER_SPEECH_END = "user_speech_end"  # last chunk sent (or cancelled: true)
    USER_SPEECH = "user_speech"  # simulator brain's intended text for the turn
    INTERRUPTED = "interrupted"  # flush marker: played_ms/unplayed_ms + cause vocab below
    UNDERRUN = "underrun"
    PERTURBATION = "perturbation"  # perturbation parameters in effect
    # Task 5: uplink receipt honesty — emitted when a send-swallow run ends
    # (first successful send after ≥1 swallowed chunk during a session reconnect)
    # or at MicStream.aclose() if a run is still open.  Fields: timestamp_ms
    # (grid time of the FIRST swallowed chunk — span START, not end), duration_ms,
    # chunks.  The `cause` field is absent; the span represents a best-effort
    # window, not a playout cut.
    UPLINK_DELIVERY_UNCONFIRMED = "uplink_delivery_unconfirmed"


class BusEvent(PermissiveModel):
    """One line of ``bus_events.jsonl`` — playout-time truth."""

    timestamp_ms: float  # single audio-bus clock
    type: str  # usually one of BusEventType; open by design
    speaker: Speaker | None = None
    turn: int | None = None
    text: str | None = None  # for user_speech: the intended utterance
    played_ms: float | None = None  # for interrupted
    unplayed_ms: float | None = None  # for interrupted
    cause: str | None = None  # for interrupted: server_yield|bench_deadline|bench_bargein_backstop
    duration_ms: float | None = None
    params: dict[str, Any] | None = None  # for perturbation events


class AuditEventType(StrEnum):
    """Audit-log event vocabulary (``audit_log.jsonl``)."""

    TOOL_CALL = "tool_call"
    TOOL_RESPONSE = "tool_response"
    USAGE_METADATA = "usage_metadata"
    SETUP_COMPLETE = "setup_complete"
    GO_AWAY = "go_away"
    SESSION_RESUMPTION = "session_resumption"
    INPUT_TRANSCRIPTION = "input_transcription"
    OUTPUT_TRANSCRIPTION = "output_transcription"
    # Task 6: socket-arrival timing diagnostics — rate-controlled at one event per
    # 500 ms bus-time bucket per direction, carrying summed bytes and message count.
    # ``wall_ms`` in these events is time.monotonic()*1000 at flush time; wall-clock
    # is allowed HERE ONLY because these rows are pure diagnostics and never feed
    # replay reconstruction.
    UPLINK_SENT = "uplink_sent"  # PCM chunks dispatched to the Live API
    DOWNLINK_RECV = "downlink_recv"  # audio payloads received from the Live API


class AuditEvent(PermissiveModel):
    """One line of ``audit_log.jsonl`` — session-API truth."""

    timestamp_ms: float  # single audio-bus clock
    type: str  # usually one of AuditEventType; open by design (same rationale as BusEvent)
    turn: int | None = None
    # tool_call / tool_response
    tool_name: str | None = None
    tool_call_id: str | None = None
    arguments: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    # usage_metadata
    usage: dict[str, Any] | None = None
    # session events
    session: dict[str, Any] | None = None
    # transcription fragments as delivered
    text: str | None = None
    finished: bool | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
