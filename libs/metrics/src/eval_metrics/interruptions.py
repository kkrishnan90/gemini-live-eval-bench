"""Interruption-density helper (realism plan F5, feeding A1 KPIs).

Counts, straight from raw ``bus_events.jsonl`` rows:

* **yields** — ``interrupted`` events: the agent's playout was flushed early
  (the server gave up the floor).
* **caller_barge_ins** — turn-indexed ``user_speech_start`` events landing
  inside an open agent playout span (the caller talked over the agent).
  Un-indexed starts are backchannels (D1), counted separately so a murmur
  during agent playout is never double-counted as a barge-in.
* **backchannels** — ``user_backchannel`` marker events.

:func:`interruption_density` normalizes their sum to per-minute units —
the F5 monotonicity gate metric (clean < cafe-6 < street-4 < crowd-3).

Pure functions over already-loaded events; no clock, no I/O.
"""

from __future__ import annotations

from eval_schemas import BusEvent, BusEventType

from .trace import has_turn_index

__all__ = [
    "BACKCHANNEL_EVENT",
    "YIELD_EVENT",
    "interruption_counts",
    "interruption_density",
]

#: Playout-flush marker — counts both server yields and caller barge-ins.
YIELD_EVENT = "interrupted"

#: Caller murmur marker emitted near the un-indexed backchannel utterance.
BACKCHANNEL_EVENT = "user_backchannel"


def interruption_counts(events: list[BusEvent]) -> dict[str, int]:
    """Break the interruption count down into yields/barge-ins/backchannels.

    Events are stably sorted by timestamp first (loaders already do this;
    kept defensive so ad-hoc callers get identical numbers).
    """
    yields = barge_ins = backchannels = 0
    agent_playing = False
    for e in sorted(events, key=lambda ev: ev.timestamp_ms):
        etype = e.type
        if etype == BusEventType.AGENT_SPEECH_START:
            agent_playing = True
        elif etype in (BusEventType.AGENT_SPEECH_END, YIELD_EVENT):
            agent_playing = False

        if etype == YIELD_EVENT:
            yields += 1
        elif etype == BACKCHANNEL_EVENT:
            backchannels += 1
        elif (
            etype == BusEventType.USER_SPEECH_START and agent_playing and has_turn_index(e)
        ):
            barge_ins += 1
    return {
        "yields": yields,
        "caller_barge_ins": barge_ins,
        "backchannels": backchannels,
    }


def interruption_density(events: list[BusEvent], duration_ms: float) -> float:
    """Interruptions per minute of call audio: yields + barge-ins + murmurs.

    ``duration_ms`` is the total call length on the bus clock. Returns 0.0
    for non-positive durations (degenerate/empty logs) rather than dividing.
    """
    if duration_ms <= 0:
        return 0.0
    total = sum(interruption_counts(events).values())
    return total * 60_000.0 / duration_ms
