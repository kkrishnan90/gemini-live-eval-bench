"""The agent leg: Live session runner for the model under test (spec §7.2).

Receive discipline
------------------
``session.receive()`` yields the messages of exactly **one model turn** and
then stops, so :meth:`AgentLeg.drain_turn` wraps one ``async for`` over it and
:meth:`AgentLeg.run` is the outer ``while not stopped`` loop. Every message
type is dispatched: audio → playout queue, transcriptions → audit + callbacks,
``interrupted`` → playout flush (played/unplayed merged into the audit row),
tool calls → executor callback + ``send_tool_response``, and every
``usage_metadata`` is persisted in full.

Reconnect semantics (spec §16 item 8)
-------------------------------------
Transparent session resumption is always on; the latest handle from
``session_resumption_update`` (when ``resumable``) is stored. On ``go_away``
(reconnect proactively at the end of the current turn) or ``APIError`` from
receive/send, the leg closes the socket, rebuilds the config with the stored
handle, and reconnects — up to ``max_reconnect_attempts`` (default 3)
connection attempts per disconnect, then :class:`AgentLegError`.

**No send replay is performed, by design.** The doc's replay-buffer discipline
applies to *ordered client content*; realtime input (our microphone audio) is
never part of the resumable ordered history — it is always treated as live
input, so there is nothing coherent to replay. Losing the milliseconds of
audio in flight across a reconnect is equivalent to a network blip on a phone
call: we resume with the handle and simply continue streaming. Trials that
reconnected are flagged via ``.resumed`` (a latency confound for metrics).

All timestamps come from the injected clock (via the AuditLog); this module
never reads time directly, except ``wall_ms`` in IO audit buckets, which reads
``time.monotonic()`` — see ``_flush_io_bucket``; diagnostics only, never replay input.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Any, Protocol

from audiobus.types import Clock
from google.genai import errors, types
from websockets.exceptions import ConnectionClosed

from .audit import AuditLog

AUDIO_IN_MIME = "audio/pcm;rate=16000"


class AgentLegError(Exception):
    """The session could not be (re)established within the attempt cap."""


class PlayoutLike(Protocol):
    """The slice of audiobus.PlayoutQueue the agent leg drives."""

    def feed(self, chunk: bytes, *, turn_hint: Any = None) -> None: ...

    def mark_turn_audio_complete(self) -> None: ...

    def flush(self) -> dict[str, float] | None: ...


@dataclass
class LegCallbacks:
    """Optional hooks wired by later phases (executor, simulator, orchestrator).

    ``on_tool_call`` receives one ``FunctionCall`` and returns the response
    payload dict for ``send_tool_response``. Transcription callbacks receive
    ``(text, finished)`` fragments as delivered.
    """

    on_tool_call: Callable[[Any], Awaitable[dict[str, Any]]] | None = None
    on_input_transcription: Callable[[str, bool], None] | None = None
    on_output_transcription: Callable[[str, bool], None] | None = None
    on_interrupted: Callable[[dict[str, float] | None], None] | None = None
    on_go_away: Callable[[Any], None] | None = None
    on_tool_call_cancellation: Callable[[list[str]], None] | None = None


class AgentLeg:
    """One Live session against the model under test, with resumption."""

    def __init__(
        self,
        model_id: str,
        live_config: types.LiveConnectConfig,
        clock: Clock,
        audit: AuditLog,
        playout: PlayoutLike,
        callbacks: LegCallbacks | None = None,
        max_reconnect_attempts: int = 3,
    ) -> None:
        self._model_id = model_id
        self._live_config = live_config
        self._clock = clock  # kept for symmetry/injection; audit stamps rows
        self._audit = audit
        self._playout = playout
        self._callbacks = callbacks or LegCallbacks()
        self._max_reconnect_attempts = max_reconnect_attempts

        self._client: Any = None
        self._cm: Any = None  # the client.aio.live.connect(...) context manager
        self._session: Any = None
        self._stopped = False
        self._go_away_pending = False
        self._turn = 0
        self._reconnect_lock = asyncio.Lock()

        self.latest_handle: str | None = None
        self.resumed = False
        self.session_id: str | None = None

        # Per-direction rate-control state for _emit_io (500 ms bus-time buckets).
        # key=-1 means "no open bucket yet"; open_bus_ms is the bus clock time of the
        # first message that opened the bucket (emitted as bus_ms so it is accurate).
        self._uplink_bucket: dict[str, Any] = {
            "key": -1,
            "open_bus_ms": 0.0,
            "bytes": 0,
            "count": 0,
        }
        self._downlink_bucket: dict[str, Any] = {
            "key": -1,
            "open_bus_ms": 0.0,
            "bytes": 0,
            "count": 0,
            "turn": None,
        }

    # ------------------------------------------------------------- lifecycle

    @asynccontextmanager
    async def connect(self, client: Any) -> AsyncIterator[AgentLeg]:
        """Open the Live session; close it (and flush the audit log) on exit."""
        self._client = client
        self._stopped = False
        await self._open_session()
        try:
            yield self
        finally:
            self._stopped = True
            await self._close_session()
            # Flush any open IO buckets before flushing the audit log file.
            self._flush_io_bucket("uplink_sent", self._uplink_bucket)
            self._flush_io_bucket("downlink_recv", self._downlink_bucket)
            self._audit.flush()

    def stop(self) -> None:
        """Ask :meth:`run` to exit after the turn in progress."""
        self._stopped = True

    async def run(self) -> None:
        """Outer receive loop: one :meth:`drain_turn` per model turn."""
        while await self.drain_turn():
            pass

    # ---------------------------------------------------------- receive side

    async def drain_turn(self) -> bool:
        """Drain exactly one model turn; reconnect on error or pending go_away.

        Returns True while the leg should keep receiving. On ``APIError`` the
        partially received turn is abandoned (the model stops generating on a
        dropped socket; there is no tail to recover) and the session is
        resumed via the stored handle.
        """
        if self._stopped:
            return False
        try:
            async for message in self._session.receive():
                await self._handle_message(message)
        except (errors.APIError, ConnectionClosed) as exc:
            await self._reconnect(f"api_error: {exc}")
            return not self._stopped
        self._turn += 1
        if self._go_away_pending and not self._stopped:
            await self._reconnect("go_away")
        return not self._stopped

    async def _handle_message(self, message: Any) -> None:
        if message.setup_complete is not None:
            self.session_id = getattr(message.setup_complete, "session_id", None)
            self._audit.emit(
                "setup_complete", turn=self._turn, session={"session_id": self.session_id}
            )

        if message.server_content is not None:
            self._handle_server_content(message)

        if message.tool_call is not None:
            await self._handle_tool_call(message.tool_call)

        if message.tool_call_cancellation is not None:
            ids = list(message.tool_call_cancellation.ids or [])
            self._audit.emit("tool_call_cancellation", turn=self._turn, payload={"ids": ids})
            # Rollback of mock side effects is the executor's job (Phase 3).
            if self._callbacks.on_tool_call_cancellation is not None:
                self._callbacks.on_tool_call_cancellation(ids)

        if message.usage_metadata is not None:
            self._audit.emit(
                "usage_metadata",
                turn=self._turn,
                usage=_dump(message.usage_metadata),
            )

        if message.go_away is not None:
            self._go_away_pending = True
            self._audit.emit(
                "go_away",
                turn=self._turn,
                session={"time_left": _stringify(getattr(message.go_away, "time_left", None))},
            )
            if self._callbacks.on_go_away is not None:
                self._callbacks.on_go_away(message.go_away)

        if message.session_resumption_update is not None:
            update = message.session_resumption_update
            if getattr(update, "resumable", False) and getattr(update, "new_handle", None):
                self.latest_handle = update.new_handle
            self._audit.emit(
                "session_resumption",
                turn=self._turn,
                session={
                    "resumable": getattr(update, "resumable", None),
                    "has_handle": bool(getattr(update, "new_handle", None)),
                    "last_consumed_client_message_index": _stringify(
                        getattr(update, "last_consumed_client_message_index", None)
                    ),
                },
            )

    def _handle_server_content(self, message: Any) -> None:
        content = message.server_content
        data = message.data  # concatenated inline audio bytes (SDK property)
        if data:
            self._playout.feed(data, turn_hint=self._turn)
            self._emit_io("downlink_recv", len(data), self._turn)

        if content.input_transcription is not None:
            self._emit_transcription("input_transcription", content.input_transcription)
            if self._callbacks.on_input_transcription is not None:
                self._callbacks.on_input_transcription(
                    content.input_transcription.text or "",
                    bool(content.input_transcription.finished),
                )
        if content.output_transcription is not None:
            self._emit_transcription("output_transcription", content.output_transcription)
            if self._callbacks.on_output_transcription is not None:
                self._callbacks.on_output_transcription(
                    content.output_transcription.text or "",
                    bool(content.output_transcription.finished),
                )

        if content.interrupted:
            flush_result = self._playout.flush(cause="server_yield")
            self._audit.emit("interrupted", turn=self._turn, **(flush_result or {}))
            if self._callbacks.on_interrupted is not None:
                self._callbacks.on_interrupted(flush_result)

        # generation_complete arrives before turn_complete; either means the
        # turn's audio has fully arrived (mark is idempotent on the queue).
        if content.generation_complete or content.turn_complete:
            self._playout.mark_turn_audio_complete()
        reason = getattr(content, "turn_complete_reason", None)
        if content.turn_complete and reason is not None:
            self._audit.emit(
                "turn_complete", turn=self._turn, payload={"reason": _stringify(reason)}
            )

    def _emit_transcription(self, event_type: str, transcription: Any) -> None:
        self._audit.emit(
            event_type,
            turn=self._turn,
            text=transcription.text,
            finished=transcription.finished,
        )

    async def _handle_tool_call(self, tool_call: Any) -> None:
        for call in tool_call.function_calls or []:
            self._audit.emit(
                "tool_call",
                turn=self._turn,
                tool_name=call.name,
                tool_call_id=call.id,
                arguments=dict(call.args or {}),
            )
            if self._callbacks.on_tool_call is None:
                continue
            response = await self._callbacks.on_tool_call(call)
            # id is optional on Vertex but passed through for exact matching.
            await self._send(
                lambda fr=response, c=call: self._session.send_tool_response(
                    function_responses=types.FunctionResponse(name=c.name, id=c.id, response=fr)
                )
            )
            self._audit.emit(
                "tool_response",
                turn=self._turn,
                tool_name=call.name,
                tool_call_id=call.id,
                response=response,
            )

    # ------------------------------------------------------------- send side

    async def send_audio(self, chunk: bytes) -> None:
        """Stream one paced uphill PCM chunk (16 kHz 16-bit LE mono)."""
        await self._send(
            lambda: self._session.send_realtime_input(
                audio=types.Blob(data=chunk, mime_type=AUDIO_IN_MIME)
            )
        )
        self._emit_io("uplink_sent", len(chunk), None)

    async def end_audio_stream(self) -> None:
        """Flush Vertex's cached realtime input when the synthetic mic pauses.

        The Live session remains open.  This is the automatic-VAD transport
        boundary for an intermittent microphone, not an end-of-session signal.
        Omitting it can let delayed input detection cancel a response after
        playout has already begun.
        """
        await self._send(lambda: self._session.send_realtime_input(audio_stream_end=True))
        self._audit.emit("input_audio_stream_end", turn=self._turn)

    async def send_text_client_content(
        self, text: str, *, role: str = "user", turn_complete: bool = True
    ) -> None:
        """Ordered client-content passthrough (Phase 4 priming, not live audio)."""
        await self._send(
            lambda: self._session.send_client_content(
                turns=types.Content(role=role, parts=[types.Part(text=text)]),
                turn_complete=turn_complete,
            )
        )

    async def _send(self, op: Callable[[], Awaitable[Any]]) -> None:
        """Run one send op; on APIError reconnect with the handle and retry once."""
        try:
            await op()
        except (errors.APIError, ConnectionClosed) as exc:
            await self._reconnect(f"send_api_error: {exc}")
            await op()

    def _emit_io(self, kind: str, nbytes: int, turn: int | None) -> None:
        """Rate-limited IO timing helper: aggregate into 500 ms bus-time buckets.

        Emits one ``uplink_sent`` or ``downlink_recv`` audit event per 500 ms
        bus-time bucket per direction, carrying summed ``bytes`` and message
        ``count``.  A bucket is flushed when the first message of a newer bucket
        arrives, or when the session context exits (see ``connect``).

        ``wall_ms = time.monotonic() * 1000`` — wall-clock is allowed HERE ONLY
        because these rows are pure diagnostics and never feed replay
        reconstruction; see AuditEventType.UPLINK_SENT / DOWNLINK_RECV.
        """
        bus_ms = self._clock.now_ms()
        bucket_key = int(bus_ms / 500)
        bucket = self._uplink_bucket if kind == "uplink_sent" else self._downlink_bucket
        if bucket["key"] == bucket_key:
            bucket["bytes"] += nbytes
            bucket["count"] += 1
        else:
            self._flush_io_bucket(kind, bucket)
            bucket["key"] = bucket_key
            bucket["open_bus_ms"] = bus_ms  # anchor bus_ms to first message in bucket
            bucket["bytes"] = nbytes
            bucket["count"] = 1
            if kind == "downlink_recv":
                bucket["turn"] = turn

    def _flush_io_bucket(self, kind: str, bucket: dict[str, Any]) -> None:
        """Emit an aggregated IO event for a completed bucket and reset the bucket."""
        if bucket["count"] == 0:
            return
        # bus_ms is anchored to when the bucket opened (first message arrival time),
        # not flush time — a rollover or session-exit flush can be up to 500 ms later.
        # wall_ms is captured at flush; wall-clock allowed HERE ONLY — diagnostics,
        # not replay inputs.
        wall_ms = time.monotonic() * 1000
        kwargs: dict[str, Any] = {
            "bus_ms": bucket["open_bus_ms"],
            "wall_ms": wall_ms,
            "bytes": bucket["bytes"],
            "count": bucket["count"],
        }
        if kind == "downlink_recv":
            kwargs["turn"] = bucket["turn"]
        self._audit.emit(kind, **kwargs)
        bucket["key"] = -1
        bucket["open_bus_ms"] = 0.0
        bucket["bytes"] = 0
        bucket["count"] = 0
        if kind == "downlink_recv":
            bucket["turn"] = None

    # ------------------------------------------------------------ resumption

    async def _reconnect(self, reason: str) -> None:
        """Close, then re-open with the stored resumption handle.

        Realtime audio in flight is intentionally not replayed (see module
        docstring). Up to ``max_reconnect_attempts`` connection attempts, each
        audit-logged; exhaustion raises :class:`AgentLegError`.
        """
        async with self._reconnect_lock:
            self._audit.emit(
                "disconnect",
                turn=self._turn,
                session={"reason": reason, "handle_stored": bool(self.latest_handle)},
            )
            await self._close_session()
            last_error: Exception | None = None
            for attempt in range(1, self._max_reconnect_attempts + 1):
                try:
                    await self._open_session()
                except Exception as exc:  # noqa: BLE001 - every connect failure retries
                    last_error = exc
                    self._audit.emit(
                        "reconnect_failed",
                        turn=self._turn,
                        session={"attempt": attempt, "error": str(exc)},
                    )
                else:
                    self.resumed = True
                    self._go_away_pending = False
                    self._audit.emit(
                        "reconnect",
                        turn=self._turn,
                        session={
                            "attempt": attempt,
                            "reason": reason,
                            "resumed_with_handle": bool(self.latest_handle),
                        },
                    )
                    return
            attempts = self._max_reconnect_attempts
            msg = f"reconnect failed after {attempts} attempts (reason: {reason})"
            raise AgentLegError(msg) from last_error

    def _connect_config(self) -> types.LiveConnectConfig:
        if not self.latest_handle:
            return self._live_config
        config = self._live_config.model_copy(deep=True)
        config.session_resumption = types.SessionResumptionConfig(
            transparent=True, handle=self.latest_handle
        )
        return config

    async def _open_session(self) -> None:
        self._cm = self._client.aio.live.connect(
            model=self._model_id, config=self._connect_config()
        )
        self._session = await self._cm.__aenter__()

    async def _close_session(self) -> None:
        cm, self._cm, self._session = self._cm, None, None
        if cm is not None:
            with suppress(Exception):
                await cm.__aexit__(None, None, None)


def _dump(obj: Any) -> dict[str, Any]:
    """Full JSON-safe dump of an SDK model (or a light fake) for persistence."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump(exclude_none=True, mode="json")
    if hasattr(obj, "__dict__"):
        return dict(obj.__dict__)
    return {"value": _stringify(obj)}


def _stringify(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return str(value)
