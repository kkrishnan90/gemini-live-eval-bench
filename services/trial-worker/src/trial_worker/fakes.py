"""Scriptable stand-ins for the google-genai Live surface (tests + later phases).

These fakes mimic only the ``AsyncSession`` surface the agent leg uses —
``receive()`` (an async iterator that drains exactly ONE scripted turn per
call, like the real SDK), plus recording ``send_realtime_input`` /
``send_tool_response`` / ``send_client_content``. Message objects are light
attribute-compatible stand-ins (same attribute names as the real
``LiveServerMessage`` tree), NOT the SDK pydantic models: fidelity against
the real SDK lives in ``tests/test_smoke_integration.py``.

Scripting model:
- a *turn* is a list whose entries are messages or exceptions; an exception
  entry is raised mid-stream (after the preceding messages were yielded);
- ``FakeLiveClient(sessions=[...])`` hands out one scripted session (or
  raises one scripted exception) per ``connect()`` call; every connect's
  ``(model, config)`` is recorded so tests can assert the resumption handle
  was passed on reconnect.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from google.genai import errors


def make_api_error(message: str = "boom", code: int = 1006) -> errors.APIError:
    """A real google-genai APIError, as the SDK raises on a dropped socket."""
    return errors.APIError(code, {"error": {"message": message, "status": "UNAVAILABLE"}})


# --------------------------------------------------------------- fake messages


@dataclass
class FakeTranscription:
    text: str | None = None
    finished: bool | None = None


@dataclass
class FakeServerContent:
    input_transcription: FakeTranscription | None = None
    output_transcription: FakeTranscription | None = None
    interrupted: bool | None = None
    generation_complete: bool | None = None
    turn_complete: bool | None = None
    turn_complete_reason: str | None = None
    model_turn: Any = None


@dataclass
class FakeFunctionCall:
    name: str
    id: str | None = None
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class FakeToolCall:
    function_calls: list[FakeFunctionCall] = field(default_factory=list)


@dataclass
class FakeToolCallCancellation:
    ids: list[str] = field(default_factory=list)


@dataclass
class FakeSetupComplete:
    session_id: str | None = None


@dataclass
class FakeGoAway:
    time_left: str | None = None


@dataclass
class FakeSessionResumptionUpdate:
    new_handle: str | None = None
    resumable: bool = False
    last_consumed_client_message_index: int | None = None


@dataclass
class FakeUsageMetadata:
    """Light stand-in; the real object is dumped via model_dump."""

    total_token_count: int = 0
    prompt_token_count: int = 0
    response_token_count: int = 0


@dataclass
class FakeServerMessage:
    """Attribute-compatible LiveServerMessage stand-in (all fields optional).

    ``data`` is a plain attribute here; on the real SDK it is a property that
    concatenates the turn's inline audio parts.
    """

    setup_complete: FakeSetupComplete | None = None
    server_content: FakeServerContent | None = None
    tool_call: FakeToolCall | None = None
    tool_call_cancellation: FakeToolCallCancellation | None = None
    usage_metadata: FakeUsageMetadata | None = None
    go_away: FakeGoAway | None = None
    session_resumption_update: FakeSessionResumptionUpdate | None = None
    data: bytes | None = None


# ------------------------------------------------------- message constructors


def audio_msg(pcm: bytes) -> FakeServerMessage:
    return FakeServerMessage(server_content=FakeServerContent(), data=pcm)


def turn_complete_msg(reason: str | None = None) -> FakeServerMessage:
    return FakeServerMessage(
        server_content=FakeServerContent(turn_complete=True, turn_complete_reason=reason)
    )


def generation_complete_msg() -> FakeServerMessage:
    return FakeServerMessage(server_content=FakeServerContent(generation_complete=True))


def input_transcription_msg(text: str, finished: bool = False) -> FakeServerMessage:
    return FakeServerMessage(
        server_content=FakeServerContent(
            input_transcription=FakeTranscription(text=text, finished=finished)
        )
    )


def output_transcription_msg(text: str, finished: bool = False) -> FakeServerMessage:
    return FakeServerMessage(
        server_content=FakeServerContent(
            output_transcription=FakeTranscription(text=text, finished=finished)
        )
    )


def interrupted_msg() -> FakeServerMessage:
    return FakeServerMessage(server_content=FakeServerContent(interrupted=True))


# ----------------------------------------------------------------- fake session


class FakeLiveSession:
    """Scripted AsyncSession stand-in.

    ``turns`` is a list of turns; each ``receive()`` call iterates the next
    one. An ``Exception`` entry inside a turn is raised mid-stream. Calling
    ``receive()`` with the script exhausted raises AssertionError (a test
    would be over-draining).
    """

    def __init__(self, turns: list[list[Any]]) -> None:
        self._turns = list(turns)
        self.realtime_inputs: list[dict[str, Any]] = []
        self.tool_responses: list[Any] = []
        self.client_contents: list[dict[str, Any]] = []
        self.closed = False

    async def receive(self):
        assert self._turns, "FakeLiveSession script exhausted: unexpected receive()"
        turn = self._turns.pop(0)
        for entry in turn:
            if isinstance(entry, Exception):
                raise entry
            yield entry

    @property
    def turns_remaining(self) -> int:
        return len(self._turns)

    async def send_realtime_input(self, **kwargs: Any) -> None:
        self.realtime_inputs.append(kwargs)

    async def send_tool_response(self, *, function_responses: Any) -> None:
        self.tool_responses.append(function_responses)

    async def send_client_content(self, **kwargs: Any) -> None:
        self.client_contents.append(kwargs)

    async def close(self) -> None:
        self.closed = True


# ------------------------------------------------------------------ fake client


class _FakeAioLive:
    def __init__(self, owner: FakeLiveClient) -> None:
        self._owner = owner

    @asynccontextmanager
    async def connect(self, *, model: str, config: Any):
        owner = self._owner
        owner.connects.append({"model": model, "config": config})
        assert owner.sessions, "FakeLiveClient: no scripted session left for connect()"
        session = owner.sessions.pop(0)
        if isinstance(session, Exception):
            raise session
        try:
            yield session
        finally:
            await session.close()


class _FakeAio:
    def __init__(self, owner: FakeLiveClient) -> None:
        self.live = _FakeAioLive(owner)


class FakeLiveClient:
    """``client.aio.live.connect`` stand-in handing out scripted sessions.

    ``sessions`` entries are consumed one per ``connect()`` call; an
    ``Exception`` entry is raised by that connect instead (for the retry-cap
    test). ``connects`` records every attempt's model + config (successful or
    not), so a test can assert that a reconnect carried the stored
    ``session_resumption.handle``.
    """

    def __init__(self, sessions: list[FakeLiveSession | Exception]) -> None:
        self.sessions = list(sessions)
        self.connects: list[dict[str, Any]] = []
        self.aio = _FakeAio(self)
