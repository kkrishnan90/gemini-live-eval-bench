"""The audit log — session-API truth (``audit_log.jsonl``, spec §7.5).

Second of the two §7.5 log streams: tool calls/responses, session events
(setup_complete, go_away, resumptions), usage_metadata, and transcription
fragments as delivered. Mirrors the shape of ``audiobus``'s JsonlEventSink
(validate at emit, buffered, ordered, close-idempotent) but is deliberately a
separate writer: bus_events.jsonl is playout-time truth owned by the recorder;
this stream is socket/API truth owned by the agent leg.

Timestamps come from the injected :class:`audiobus.types.Clock` — the same
single clock instance the bus uses, so the two streams merge cleanly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from audiobus.types import Clock
from eval_schemas import AuditEvent


class AuditLog:
    """JSONL writer emitting one validated ``eval_schemas.AuditEvent`` per line.

    ``AuditEvent.type`` is an open string by design (new emitters must not
    require a schema release); events are validated at emit time and written
    to a buffered handle in emit order.
    """

    def __init__(self, path: Path | str, clock: Clock) -> None:
        self.path = Path(path)
        self.count = 0
        self._clock = clock
        self._closed = False
        self._fh = self.path.open("w", encoding="utf-8")

    def emit(self, event_type: str, /, **fields: Any) -> AuditEvent:
        """Append one event, timestamped now on the injected clock."""
        if self._closed:
            msg = f"AuditLog {self.path} is closed"
            raise ValueError(msg)
        event = AuditEvent(timestamp_ms=self._clock.now_ms(), type=event_type, **fields)
        self._fh.write(event.model_dump_json(exclude_none=True) + "\n")
        self.count += 1
        return event

    def flush(self) -> None:
        if not self._closed:
            self._fh.flush()

    def close(self) -> None:
        """Flush and close the file. Safe to call twice."""
        if self._closed:
            return
        self._closed = True
        self._fh.close()
