"""Conversation-trace builder (spec §7.5, S2S branch).

Merges the two frozen artifact streams — ``bus_events.jsonl`` (playout-time
truth) and ``audit_log.jsonl`` (session-API truth) — into the derived third
stream of §7.5: a linear, tool-call-interleaved conversation trace with
turn indexing and interruption annotation.

S2S rules implemented exactly per §7.5:

* **Turn boundaries** come exclusively from ``user_speech_start`` bus events.
  Turn 0 is reserved for the agent greeting (any agent speech before the
  first user speech). The counter advances per user speech start *provided
  the agent has spoken since the last advance* — otherwise the user content
  merges into the current turn (``TurnRecord.merged``). Tool activity alone
  does not count as "the agent has spoken".
* **Assistant text** comes from ``output_transcription`` audit rows (S2S has
  no intended-text stream; ``intended_assistant_turns`` is empty by
  construction). **User text** comes from ``input_transcription`` rows when
  present, else from the bus ``user_speech`` intended-text events.
* **Noise-only rollback** (§7.5 edge case a): a user speech segment with no
  matching input-transcription text and no ``user_speech`` intended text is
  rolled back — it consumes no turn index and produces no trace entry; it is
  kept on ``Trace.rolled_back_user_segments`` for diagnostics.
* **Interruption annotation**: an agent segment cut by an ``interrupted``
  bus event while a user segment opened during its playout is decorated
  ``[likely cut off by user]`` and the barging user entry gets
  ``[user interrupts]`` (turn flag ``likely_cut_off_by_user``). Symmetric:
  a ``user_speech_end`` with ``cancelled: true`` while an agent segment
  started during the user's speech yields ``[assistant interrupts]`` /
  ``[likely cut off by assistant]`` (flag ``likely_cut_off_by_assistant``).
* **Backchannels** (realism plan D1): caller utterances whose
  ``user_speech_start`` carries no explicit ``turn_index`` are not
  conversational turns — they are excluded from turn indexing and from the
  linear trace entirely, and listed on ``Trace.backchannels``
  (timestamp + duration [+ text]) instead. A span qualifies as a
  backchannel when it has recognized text or pairs with a ``user_backchannel``
  bus event; an un-indexed span with neither stays on the noise-only
  rollback path (legacy behavior, byte-deterministic on old fixtures).
* **Self-truncation** (realism plan G4 / EVA App E.1/M.1.1): an utterance
  ending <150 ms after its start, or flushed with no opposite-side speech
  inside it (agent ``interrupted`` with no barging user segment; user
  ``cancelled`` with no barging agent segment), was likely cut off by its
  own speaker — decorated ``[speaker likely cut itself off]``, completing
  the five-tag EVA interruption set (``INTERRUPTION_TAGS``).
* **Late-fragment hold** (§7.5 edge case b): output-transcription fragments
  are grouped into utterances split on ``finished: true`` and paired with
  agent playout segments *in order*, so fragments that arrive after a
  barge-in still land on the interrupted utterance, never on the next turn.
  Input-transcription utterances are attributed by timing (the user segment
  with the greatest start at or before the utterance's first fragment),
  which survives noise-only segments in between.

Attribution simplifications (documented deviations, deterministic by
construction): transcription fragments are treated as deltas and
concatenated verbatim; if there are more output utterances than agent
playout segments the surplus is appended to the last segment (cannot occur
in well-formed logs). Chronological ties are broken user-start, tool_call,
tool_response, agent-start.

Pure functions: no clock, no I/O beyond the two loaders.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from eval_schemas import AuditEvent, AuditEventType, BusEvent, BusEventType

__all__ = [
    "AgentSegment",
    "Backchannel",
    "INTERRUPTION_TAGS",
    "SELF_TRUNCATION_MS",
    "ToolCallRecord",
    "Trace",
    "TraceEntry",
    "TurnRecord",
    "UserSegment",
    "build_trace",
    "has_turn_index",
    "load_audit_events",
    "load_bus_events",
]

# ---------------------------------------------------------------------------
# Interruption tag set (realism plan G4, EVA App E.1/M.1.1)
# ---------------------------------------------------------------------------

#: The complete EVA interruption-tag vocabulary emitted into transcripts.
INTERRUPTION_TAGS: tuple[str, ...] = (
    "[user interrupts]",  # barging caller entry (prefix)
    "[assistant interrupts]",  # barging agent entry (prefix)
    "[likely cut off by user]",  # agent utterance cut by the caller (suffix)
    "[likely cut off by assistant]",  # caller utterance cut by the agent (suffix)
    "[speaker likely cut itself off]",  # self-truncation, no opposite side
)

#: An utterance ending within this window of its start was likely truncated
#: by its own speaker (endpointing artifact / TTS flush), not completed.
SELF_TRUNCATION_MS = 150.0

#: Max distance from a ``user_backchannel`` event to a span boundary for the
#: two to pair as one murmur (worker emits the marker right after speaking).
BACKCHANNEL_PAIRING_WINDOW_MS = 2000.0

# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def has_turn_index(event: BusEvent) -> bool:
    """True when a bus event carries an explicit conversational turn index.

    Backchannel utterances (D1) are spoken without ``turn_index``; this is
    the shared predicate separating them from turn-indexed caller speech.
    """
    extra = event.__pydantic_extra__ or {}
    return "turn_index" in extra or event.turn is not None


def load_bus_events(path: str | Path) -> list[BusEvent]:
    """Load and validate ``bus_events.jsonl``, stably sorted by timestamp."""
    events = [
        BusEvent.model_validate(json.loads(line))
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return sorted(events, key=lambda e: e.timestamp_ms)  # stable: file order kept on ties


def load_audit_events(path: str | Path) -> list[AuditEvent]:
    """Load and validate ``audit_log.jsonl``, stably sorted by timestamp."""
    events = [
        AuditEvent.model_validate(json.loads(line))
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return sorted(events, key=lambda e: e.timestamp_ms)


# ---------------------------------------------------------------------------
# Segments (intermediate, exposed for tests / turn-taking)
# ---------------------------------------------------------------------------


@dataclass
class AgentSegment:
    """One contiguous agent playout span (agent_speech_start → end/flush)."""

    start_ms: float
    end_ms: float | None = None
    duration_ms: float | None = None
    starved_ms: float = 0.0
    interrupted: bool = False  # closed by an ``interrupted`` bus event
    played_ms: float | None = None
    unplayed_ms: float | None = None
    text: str = ""  # paired output_transcription utterance
    turn_index: int | None = None
    cut_by_user: bool = False  # interrupted AND a user segment opened mid-playout
    self_cut_off: bool = False  # flushed with no barger, or ended < SELF_TRUNCATION_MS


@dataclass
class UserSegment:
    """One contiguous user uplink span (user_speech_start → user_speech_end)."""

    start_ms: float
    end_ms: float | None = None
    cancelled: bool = False
    turn_hint: int | None = None  # emitter's ``turn_index`` field (advisory only)
    indexed: bool = True  # False: no explicit turn_index on start (backchannel)
    intended_text: str = ""  # bus ``user_speech`` text
    transcript_text: str = ""  # concatenated input_transcription fragments
    noise_only: bool = False
    merged: bool = False
    turn_index: int | None = None
    cut_by_agent: bool = False  # cancelled AND an agent segment started mid-speech
    self_cut_off: bool = False  # cancelled with no barger, or ended < SELF_TRUNCATION_MS

    @property
    def text(self) -> str:
        return self.transcript_text or self.intended_text


@dataclass
class Backchannel:
    """A caller murmur priced out of the conversation (realism plan D1).

    Spoken without a ``turn_index`` while the agent holds the floor; kept
    here (timestamp + duration + recognized text) instead of the turn table.
    """

    start_ms: float
    end_ms: float | None = None
    text: str = ""

    @property
    def duration_ms(self) -> float | None:
        if self.end_ms is None:
            return None
        return self.end_ms - self.start_ms


# ---------------------------------------------------------------------------
# Trace data model
# ---------------------------------------------------------------------------


@dataclass
class ToolCallRecord:
    timestamp_ms: float
    tool_name: str | None
    tool_call_id: str | None
    arguments: dict | None = None
    response: dict | None = None
    response_timestamp_ms: float | None = None


@dataclass
class TraceEntry:
    """One line of the linear trace. ``kind`` ∈ user|agent|tool_call|tool_response."""

    kind: str
    turn_index: int
    timestamp_ms: float
    text: str = ""
    tool_name: str | None = None
    tool_call_id: str | None = None
    payload: dict | None = None  # tool arguments or response
    prefix: list[str] = field(default_factory=list)  # e.g. "[user interrupts]"
    suffix: list[str] = field(default_factory=list)  # e.g. "[likely cut off by user]"

    def render(self) -> str:
        pre = "".join(f"{p} " for p in self.prefix)
        suf = "".join(f" {s}" for s in self.suffix)
        if self.kind == "tool_call":
            args = json.dumps(self.payload or {}, sort_keys=True)
            return f"[turn {self.turn_index}] tool_call: {self.tool_name}({args})"
        if self.kind == "tool_response":
            resp = json.dumps(self.payload or {}, sort_keys=True)
            return f"[turn {self.turn_index}] tool_response: {self.tool_name} -> {resp}"
        return f"[turn {self.turn_index}] {self.kind}: {pre}{self.text}{suf}"


@dataclass
class TurnRecord:
    """Per-turn table row (spec §7.5), the input of the Turn-Taking metric.

    ``user_start_ms``/``user_end_ms`` are None only for turn 0 (greeting).
    ``barge_in_overlaps_ms``: one entry per agent barge-in into this turn's
    user speech — ``user_end − agent_start`` (the user kept talking that long
    over the agent before yielding). ``post_interrupt_restart_gap_ms``: set on
    a turn whose agent speech was cut by the user, when the agent restarted
    while user speech was still open — gap between flush and restart.
    """

    index: int
    user_start_ms: float | None = None
    user_end_ms: float | None = None
    agent_start_ms: float | None = None
    agent_end_ms: float | None = None
    starved_ms: float = 0.0
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    likely_cut_off_by_user: bool = False
    likely_cut_off_by_assistant: bool = False
    merged: bool = False
    user_text: str = ""
    agent_text: str = ""
    barge_in_overlaps_ms: list[float] = field(default_factory=list)
    post_interrupt_restart_gap_ms: float | None = None
    user_segments: list[UserSegment] = field(default_factory=list)
    agent_segments: list[AgentSegment] = field(default_factory=list)


@dataclass
class Trace:
    """Linear entries + per-turn tables (the derived stream of §7.5)."""

    entries: list[TraceEntry] = field(default_factory=list)
    turns: list[TurnRecord] = field(default_factory=list)
    rolled_back_user_segments: list[UserSegment] = field(default_factory=list)
    backchannels: list[Backchannel] = field(default_factory=list)

    def turn(self, index: int) -> TurnRecord:
        for t in self.turns:
            if t.index == index:
                return t
        raise KeyError(index)

    def to_text(self) -> str:
        """Judge-facing linear transcript (spec Appendix C consumers)."""
        return "\n".join(entry.render() for entry in self.entries)


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def _segment_bus(
    bus_events: list[BusEvent],
) -> tuple[list[UserSegment], list[AgentSegment], list[BusEvent]]:
    """Pair start/end bus events into segments; return leftover user_speech texts."""
    user_segments: list[UserSegment] = []
    agent_segments: list[AgentSegment] = []
    speech_texts: list[BusEvent] = []
    open_user: UserSegment | None = None
    open_agent: AgentSegment | None = None

    for e in bus_events:
        extra = e.__pydantic_extra__ or {}
        if e.type == BusEventType.USER_SPEECH_START:
            open_user = UserSegment(
                start_ms=e.timestamp_ms,
                turn_hint=extra.get("turn_index", e.turn),
                # Backchannels are spoken WITHOUT turn_index (D1); its absence
                # is the marker that this span must not index a turn.
                indexed=has_turn_index(e),
            )
            user_segments.append(open_user)
        elif e.type == BusEventType.USER_SPEECH_END:
            if open_user is not None:
                open_user.end_ms = e.timestamp_ms
                open_user.cancelled = bool(extra.get("cancelled", False))
                open_user = None
        elif e.type == BusEventType.USER_SPEECH:
            speech_texts.append(e)
        elif e.type == BusEventType.AGENT_SPEECH_START:
            if open_agent is not None:  # defensive: close a dangling segment
                open_agent.end_ms = e.timestamp_ms
            open_agent = AgentSegment(start_ms=e.timestamp_ms)
            agent_segments.append(open_agent)
        elif e.type == BusEventType.AGENT_SPEECH_END:
            if open_agent is not None:
                open_agent.end_ms = e.timestamp_ms
                open_agent.duration_ms = e.duration_ms
                open_agent.starved_ms = float(extra.get("starved_ms", 0.0) or 0.0)
                open_agent = None
        elif e.type == BusEventType.INTERRUPTED:
            if open_agent is not None:
                open_agent.end_ms = e.timestamp_ms
                open_agent.interrupted = True
                open_agent.played_ms = e.played_ms
                open_agent.unplayed_ms = e.unplayed_ms
                open_agent.duration_ms = e.played_ms
                open_agent = None
        # underrun / perturbation: not part of the trace

    return user_segments, agent_segments, speech_texts


def _attach_intended_text(segments: list[UserSegment], speech_texts: list[BusEvent]) -> None:
    """Attach bus ``user_speech`` intended text to user segments.

    Preference order: matching ``turn_index``/``turn`` hint, else the segment
    whose window contains the event, else the last segment started at or
    before the event, else the first segment.
    """
    for e in speech_texts:
        if not e.text:
            continue
        extra = e.__pydantic_extra__ or {}
        hint = extra.get("turn_index", e.turn)
        target: UserSegment | None = None
        if hint is not None:
            target = next((s for s in segments if s.turn_hint == hint), None)
        if target is None:
            for s in segments:
                contains = s.end_ms is None or e.timestamp_ms <= s.end_ms
                if s.start_ms <= e.timestamp_ms and contains:
                    target = s
                    break
        if target is None:
            before = [s for s in segments if s.start_ms <= e.timestamp_ms]
            target = before[-1] if before else (segments[0] if segments else None)
        if target is not None:
            target.intended_text = (target.intended_text + " " + e.text).strip()


def _utterances(fragments: list[AuditEvent]) -> list[tuple[float, str]]:
    """Group transcription fragments into (first_ts, text) utterances.

    Fragments are deltas; an utterance closes on ``finished: true``. A
    trailing unfinished group still yields an utterance (interrupted case).
    """
    out: list[tuple[float, str]] = []
    buf: list[str] = []
    first_ts: float | None = None
    for f in fragments:
        if f.text:
            if first_ts is None:
                first_ts = f.timestamp_ms
            buf.append(f.text)
        elif first_ts is None and f.finished:
            continue  # finished marker with no text and nothing buffered
        if f.finished:
            if first_ts is not None:
                out.append((first_ts, "".join(buf).strip()))
            buf, first_ts = [], None
    if first_ts is not None:
        out.append((first_ts, "".join(buf).strip()))
    return [(ts, text) for ts, text in out if text]


def _attach_transcripts(
    user_segments: list[UserSegment],
    agent_segments: list[AgentSegment],
    audit_events: list[AuditEvent],
) -> None:
    input_frags = [e for e in audit_events if e.type == AuditEventType.INPUT_TRANSCRIPTION]
    output_frags = [e for e in audit_events if e.type == AuditEventType.OUTPUT_TRANSCRIPTION]

    # Input: timing attribution — last user segment started at or before the
    # utterance's first fragment (fragments trail speech onset).
    for ts, text in _utterances(input_frags):
        before = [s for s in user_segments if s.start_ms <= ts]
        target = before[-1] if before else (user_segments[0] if user_segments else None)
        if target is not None:
            target.transcript_text = (target.transcript_text + " " + text).strip()

    # Output: order pairing — fragments arrive at generation time (may precede
    # playout start behind the jitter buffer), so utterance k ↔ playout
    # segment k. Surplus utterances append to the last segment.
    out = _utterances(output_frags)
    for i, (_ts, text) in enumerate(out):
        if not agent_segments:
            break
        seg = agent_segments[min(i, len(agent_segments) - 1)]
        seg.text = (seg.text + " " + text).strip()


def _mark_interruptions(
    user_segments: list[UserSegment], agent_segments: list[AgentSegment]
) -> None:
    for a in agent_segments:
        if a.interrupted and a.end_ms is not None:
            a.cut_by_user = any(a.start_ms < u.start_ms <= a.end_ms for u in user_segments)
    for u in user_segments:
        if u.cancelled and u.end_ms is not None:
            u.cut_by_agent = any(u.start_ms < a.start_ms < u.end_ms for a in agent_segments)
    # Self-truncation (G4): a flush with no opposite-side speech inside the
    # utterance, or an utterance ending almost immediately after it started.
    for a in agent_segments:
        duration = a.end_ms - a.start_ms if a.end_ms is not None else None
        a.self_cut_off = (a.interrupted and not a.cut_by_user) or (
            duration is not None and duration < SELF_TRUNCATION_MS
        )
    for u in user_segments:
        if u.noise_only:
            continue  # no acoustic content to truncate; stays on the rollback path
        duration = u.end_ms - u.start_ms if u.end_ms is not None else None
        u.self_cut_off = (u.cancelled and not u.cut_by_agent) or (
            duration is not None and duration < SELF_TRUNCATION_MS
        )


# ---------------------------------------------------------------------------
# Backchannels (realism plan D1)
# ---------------------------------------------------------------------------


def _distance_to_span(event_ts: float, start_ms: float, end_ms: float | None) -> float:
    """Distance from ``event_ts`` to the [start, end] span (0 when inside)."""
    if event_ts < start_ms:
        return start_ms - event_ts
    if end_ms is None or event_ts <= end_ms:
        return 0.0
    return event_ts - end_ms


def _collect_backchannels(
    user_segments: list[UserSegment], bus_events: list[BusEvent]
) -> tuple[list[UserSegment], list[UserSegment], list[BusEvent]]:
    """Partition un-indexed user spans into backchannels vs noise rollbacks.

    A span whose ``user_speech_start`` carried no explicit ``turn_index`` is
    a backchannel iff it has recognized text (input transcription) or pairs
    with a ``user_backchannel`` bus event within
    :data:`BACKCHANNEL_PAIRING_WINDOW_MS`; otherwise it keeps the legacy
    noise-only rollback path. Marker tokens fill spans with no transcript.
    Returns ``(backchannel_spans, rollback_spans, unmatched_markers)`` in
    chronological order; an unmatched marker found no span to pair with.
    """
    markers = sorted(
        (e for e in bus_events if e.type == "user_backchannel"),
        key=lambda e: e.timestamp_ms,
    )
    candidates = [u for u in user_segments if not u.indexed]
    unmatched: list[BusEvent] = []

    for marker in markers:
        best: UserSegment | None = None
        best_distance = BACKCHANNEL_PAIRING_WINDOW_MS
        for span in candidates:
            distance = _distance_to_span(marker.timestamp_ms, span.start_ms, span.end_ms)
            if distance < best_distance:
                best, best_distance = span, distance
        if best is None:
            unmatched.append(marker)
        elif (token := marker.text or "") and not best.text.strip():
            best.transcript_text = token  # murmur token fills an unrecognized span

    # Single chronological pass keeps all output lists timestamp-ordered.
    backchannels: list[UserSegment] = []
    rolled_back: list[UserSegment] = []
    for u in user_segments:
        if u.indexed:
            if u.noise_only:
                rolled_back.append(u)
        elif u.text.strip():
            backchannels.append(u)
        else:
            rolled_back.append(u)
    return backchannels, rolled_back, unmatched


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

_PRIO = {"user": 0, "tool_call": 1, "tool_response": 2, "agent": 3}


def build_trace(
    bus_events: list[BusEvent],
    audit_events: list[AuditEvent],
    *,
    user_text_source: Literal["as_heard", "authored"] = "as_heard",
) -> Trace:
    """Build the derived conversation trace from the two log streams.

    ``as_heard`` (the default) renders caller text from the benchmarked
    agent's input transcription, falling back to the simulator-authored bus
    text. This remains the scoring view: perturbations are expected to affect
    what the agent hears.

    ``authored`` renders caller text from the simulator's pre-perturbation
    ``user_speech`` event, falling back to input transcription only when an
    authored event is unavailable. The validation gate uses this view when
    deciding whether the simulator followed its decision tree; otherwise an
    intentional noisy channel can be mistaken for simulator corruption.
    Agent text and all timing, tool, and interruption evidence are identical
    in both views.
    """
    if user_text_source not in {"as_heard", "authored"}:
        raise ValueError(f"unsupported user_text_source: {user_text_source}")

    def rendered_user_text(segment: UserSegment) -> str:
        if user_text_source == "authored":
            return segment.intended_text or segment.transcript_text
        return segment.transcript_text or segment.intended_text

    user_segments, agent_segments, speech_texts = _segment_bus(bus_events)
    _attach_intended_text(user_segments, speech_texts)
    _attach_transcripts(user_segments, agent_segments, audit_events)
    for u in user_segments:
        u.noise_only = not rendered_user_text(u).strip()
    _mark_interruptions(user_segments, agent_segments)

    trace = Trace()
    backchannel_spans, rolled_back, unmatched_markers = _collect_backchannels(
        user_segments, bus_events
    )
    trace.backchannels = sorted(
        [Backchannel(u.start_ms, u.end_ms, u.text) for u in backchannel_spans]
        + [Backchannel(e.timestamp_ms, None, e.text or "") for e in unmatched_markers],
        key=lambda b: b.start_ms,
    )
    trace.rolled_back_user_segments = rolled_back

    # Chronological walk items: (ts, priority, kind, obj)
    items: list[tuple[float, int, str, object]] = []
    for u in user_segments:
        if not u.noise_only and u.indexed:  # D1: un-indexed spans never index a turn
            items.append((u.start_ms, _PRIO["user"], "user", u))
    for a in agent_segments:
        items.append((a.start_ms, _PRIO["agent"], "agent", a))
    tool_calls_by_id: dict[str, ToolCallRecord] = {}
    for e in audit_events:
        if e.type == AuditEventType.TOOL_CALL:
            items.append((e.timestamp_ms, _PRIO["tool_call"], "tool_call", e))
        elif e.type == AuditEventType.TOOL_RESPONSE:
            items.append((e.timestamp_ms, _PRIO["tool_response"], "tool_response", e))
    items.sort(key=lambda it: (it[0], it[1]))

    turns: dict[int, TurnRecord] = {}

    def turn_for(index: int) -> TurnRecord:
        if index not in turns:
            turns[index] = TurnRecord(index=index)
        return turns[index]

    current = 0
    # The first (non-noise) user speech always advances to turn 1 — turn 0 is
    # reserved for the greeting whether or not one occurred.
    agent_spoken_since_advance = True
    agent_entry_by_segment: dict[int, TraceEntry] = {}
    user_entry_by_segment: dict[int, TraceEntry] = {}

    for ts, _prio, kind, obj in items:
        if kind == "user":
            u = obj
            assert isinstance(u, UserSegment)
            if agent_spoken_since_advance:
                current += 1
                agent_spoken_since_advance = False
            else:
                u.merged = True
                turn_for(current).merged = True
            u.turn_index = current
            rec = turn_for(current)
            rec.user_segments.append(u)
            if rec.user_start_ms is None:
                rec.user_start_ms = u.start_ms
            rec.user_end_ms = u.end_ms if u.end_ms is not None else rec.user_end_ms
            user_text = rendered_user_text(u)
            rec.user_text = (rec.user_text + " " + user_text).strip()
            entry = TraceEntry(kind="user", turn_index=current, timestamp_ms=ts, text=user_text)
            user_entry_by_segment[id(u)] = entry
            trace.entries.append(entry)
        elif kind == "agent":
            a = obj
            assert isinstance(a, AgentSegment)
            agent_spoken_since_advance = True
            a.turn_index = current
            rec = turn_for(current)
            rec.agent_segments.append(a)
            if rec.agent_start_ms is None:
                rec.agent_start_ms = a.start_ms
            if a.end_ms is not None:
                rec.agent_end_ms = a.end_ms
            rec.starved_ms += a.starved_ms
            rec.agent_text = (rec.agent_text + " " + a.text).strip()
            entry = TraceEntry(kind="agent", turn_index=current, timestamp_ms=ts, text=a.text)
            agent_entry_by_segment[id(a)] = entry
            trace.entries.append(entry)
        elif kind == "tool_call":
            e = obj
            assert isinstance(e, AuditEvent)
            record = ToolCallRecord(
                timestamp_ms=e.timestamp_ms,
                tool_name=e.tool_name,
                tool_call_id=e.tool_call_id,
                arguments=e.arguments,
            )
            if e.tool_call_id:
                tool_calls_by_id[e.tool_call_id] = record
            turn_for(current).tool_calls.append(record)
            trace.entries.append(
                TraceEntry(
                    kind="tool_call",
                    turn_index=current,
                    timestamp_ms=ts,
                    tool_name=e.tool_name,
                    tool_call_id=e.tool_call_id,
                    payload=e.arguments,
                )
            )
        else:  # tool_response
            e = obj
            assert isinstance(e, AuditEvent)
            if e.tool_call_id and e.tool_call_id in tool_calls_by_id:
                rec_tc = tool_calls_by_id[e.tool_call_id]
                rec_tc.response = e.response
                rec_tc.response_timestamp_ms = e.timestamp_ms
            trace.entries.append(
                TraceEntry(
                    kind="tool_response",
                    turn_index=current,
                    timestamp_ms=ts,
                    tool_name=e.tool_name,
                    tool_call_id=e.tool_call_id,
                    payload=e.response,
                )
            )

    _annotate_interruptions(
        trace, turns, user_segments, agent_segments, agent_entry_by_segment, user_entry_by_segment
    )
    _annotate_self_cutoffs(
        agent_segments, user_segments, agent_entry_by_segment, user_entry_by_segment
    )

    trace.turns = [turns[i] for i in sorted(turns)]
    return trace


def _annotate_interruptions(
    trace: Trace,
    turns: dict[int, TurnRecord],
    user_segments: list[UserSegment],
    agent_segments: list[AgentSegment],
    agent_entry_by_segment: dict[int, TraceEntry],
    user_entry_by_segment: dict[int, TraceEntry],
) -> None:
    """Apply §7.5 interruption decorations and turn flags after assembly."""
    sorted_agents = sorted(agent_segments, key=lambda a: a.start_ms)

    for a in agent_segments:
        if not (a.cut_by_user and a.end_ms is not None):
            continue
        if a.turn_index is not None and a.turn_index in turns:
            rec = turns[a.turn_index]
            rec.likely_cut_off_by_user = True
            # Post-interrupt restart: next agent segment starting while user
            # speech is still open → gap between flush and restart.
            nxt = next((n for n in sorted_agents if n.start_ms >= a.end_ms and n is not a), None)
            if nxt is not None and any(
                u.start_ms <= nxt.start_ms and (u.end_ms is None or nxt.start_ms < u.end_ms)
                for u in user_segments
            ):
                rec.post_interrupt_restart_gap_ms = nxt.start_ms - a.end_ms
        entry = agent_entry_by_segment.get(id(a))
        if entry is not None:
            entry.suffix.append("[likely cut off by user]")
        # decorate the barging user entry
        barger = next((u for u in user_segments if a.start_ms < u.start_ms <= a.end_ms), None)
        if barger is not None:
            u_entry = user_entry_by_segment.get(id(barger))
            if u_entry is not None and "[user interrupts]" not in u_entry.prefix:
                u_entry.prefix.append("[user interrupts]")

    for u in user_segments:
        if not (u.cut_by_agent and u.end_ms is not None):
            continue
        if u.turn_index is not None and u.turn_index in turns:
            rec = turns[u.turn_index]
            rec.likely_cut_off_by_assistant = True
            for a in agent_segments:
                if u.start_ms < a.start_ms < u.end_ms:
                    rec.barge_in_overlaps_ms.append(u.end_ms - a.start_ms)
        entry = user_entry_by_segment.get(id(u))
        if entry is not None:
            entry.suffix.append("[likely cut off by assistant]")
        for a in agent_segments:
            if u.start_ms < a.start_ms < u.end_ms:
                a_entry = agent_entry_by_segment.get(id(a))
                if a_entry is not None and "[assistant interrupts]" not in a_entry.prefix:
                    a_entry.prefix.append("[assistant interrupts]")


def _annotate_self_cutoffs(
    agent_segments: list[AgentSegment],
    user_segments: list[UserSegment],
    agent_entry_by_segment: dict[int, TraceEntry],
    user_entry_by_segment: dict[int, TraceEntry],
) -> None:
    """Tag self-truncations (G4): ``[speaker likely cut itself off]``.

    Fires on an utterance ending < :data:`SELF_TRUNCATION_MS` after its start
    or flushed with no opposite-side speech inside it. Mutually exclusive
    with the barge-in cut-off tags by construction (``_mark_interruptions``
    only sets ``self_cut_off`` when the opposite side did not cause the cut).
    Backchannel/noise spans have no trace entries and are skipped naturally.
    """
    tag = "[speaker likely cut itself off]"

    def _tag(entries_by_segment: dict[int, TraceEntry], seg: AgentSegment | UserSegment) -> None:
        if not seg.self_cut_off:
            return
        entry = entries_by_segment.get(id(seg))
        if entry is not None and tag not in entry.suffix:
            entry.suffix.append(tag)

    for a in agent_segments:
        _tag(agent_entry_by_segment, a)
    for u in user_segments:
        _tag(user_entry_by_segment, u)
