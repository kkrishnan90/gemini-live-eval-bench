"""Response Latency diagnostic (spec §9.7): per-class stats + per-turn decomposition.

Builds on :func:`eval_metrics.turntaking.response_latency_stats` (mean/p50/p95
per turn class, playout truth) and adds the decomposition §9.7 asks for:
"first-audio-byte vs playout-start".

Per scored turn:

* ``first_audio_gap_ms`` — ``agent_start_ms − user_end_ms`` on the bus clock:
  user stopped speaking → first agent sample actually *played*. This is the
  bus-level truth and is always available when the agent responded. It is the
  raw signed gap: negative means the agent started while the user was still
  speaking (barge-in). The per-class stats keep the turn-taking convention
  (clamped at 0) so they match the scoring inputs exactly.
* ``generation_first_byte_gap_ms`` — generation-time first byte. The audit
  log does not timestamp raw audio chunks, so the honest proxy is the
  earliest ``output_transcription`` fragment **with text** whose timestamp
  falls inside the turn's response window ``[user_end, agent_end]``.
  Taking "the first output_transcription or usage row per audit turn" is
  WRONG: empty ``finished`` markers and usage rows for *cancelled* generations
  precede the real output (see live-trial-5 turn 0), and the session API's
  turn counter drifts from trace turn indices — hence the timing join.
  When the turn has no textual output fragment in its window (audio-only
  output, truncated logs) the value is ``None``. No number is ever fabricated.
* ``playout_buffer_delay_ms`` — ``agent_start_ms − first fragment ts``: time
  the first byte spent behind the jitter buffer before playout. ``None``
  whenever the generation gap is ``None``.

Resumed trials are segregated via the ``resumed`` flag, carried on the report
so aggregators can bucket them separately (§9.7: "report separately for
resumed trials"); the numbers themselves are computed identically.

Pure functions; no clock, no I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from eval_schemas import AuditEvent, AuditEventType

from .trace import Trace, TurnRecord
from .turntaking import TurnClass, _is_tool_turn, _scoreable, response_latency_stats

__all__ = ["LatencyReport", "TurnLatency", "latency_report"]


@dataclass
class TurnLatency:
    """Per-turn latency decomposition row (all times on the bus clock)."""

    index: int
    turn_class: str  # plain | tool | no_response
    first_audio_gap_ms: float | None = None  # user_end -> playout start (raw, signed)
    generation_first_byte_gap_ms: float | None = None  # user_end -> earliest audited output
    playout_buffer_delay_ms: float | None = None  # earliest audited output -> playout start

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "turn_class": self.turn_class,
            "first_audio_gap_ms": self.first_audio_gap_ms,
            "generation_first_byte_gap_ms": self.generation_first_byte_gap_ms,
            "playout_buffer_delay_ms": self.playout_buffer_delay_ms,
        }


@dataclass
class LatencyReport:
    """§9.7 Response Latency diagnostic output."""

    per_class: dict[str, dict[str, float | int]] = field(default_factory=dict)
    per_turn: list[TurnLatency] = field(default_factory=list)
    resumed: bool = False

    def to_dict(self) -> dict:
        return {
            "per_class": {k: dict(v) for k, v in sorted(self.per_class.items())},
            "per_turn": [t.to_dict() for t in self.per_turn],
            "resumed": self.resumed,
        }


def _first_output_ts(turn: TurnRecord, audit_events: list[AuditEvent]) -> float | None:
    """Earliest textual output_transcription fragment in the turn's window.

    Window: ``[user_end_ms, agent_end_ms]`` (open-ended if the segment never
    closed). Empty fragments (bare ``finished`` markers) never count.
    """
    if turn.user_end_ms is None:
        return None
    hi = turn.agent_end_ms if turn.agent_end_ms is not None else math.inf
    candidates = [
        e.timestamp_ms
        for e in audit_events
        if e.type == AuditEventType.OUTPUT_TRANSCRIPTION
        and e.text
        and turn.user_end_ms <= e.timestamp_ms <= hi
    ]
    return min(candidates) if candidates else None


def latency_report(
    trace: Trace,
    audit_events: list[AuditEvent] | None = None,
    *,
    resumed: bool = False,
) -> LatencyReport:
    """§9.7 Response Latency: per-class mean/p50/p95 + per-turn decomposition.

    ``audit_events`` enables the generation-time decomposition; without them
    (bus-only replay) the generation fields stay honestly ``None``.
    """
    per_turn: list[TurnLatency] = []
    for turn in trace.turns:
        if not _scoreable(turn):
            continue  # turn 0 / no user speech: no response-latency semantics
        if turn.agent_start_ms is None:
            per_turn.append(TurnLatency(index=turn.index, turn_class="no_response"))
            continue
        turn_class = TurnClass.TOOL.value if _is_tool_turn(turn) else TurnClass.PLAIN.value
        row = TurnLatency(
            index=turn.index,
            turn_class=turn_class,
            first_audio_gap_ms=turn.agent_start_ms - turn.user_end_ms,  # type: ignore[operator]
        )
        if audit_events:
            first_out = _first_output_ts(turn, audit_events)
            if first_out is not None:
                row.generation_first_byte_gap_ms = first_out - turn.user_end_ms  # type: ignore[operator]
                row.playout_buffer_delay_ms = turn.agent_start_ms - first_out
        per_turn.append(row)

    return LatencyReport(
        per_class=response_latency_stats(trace),
        per_turn=per_turn,
        resumed=resumed,
    )
