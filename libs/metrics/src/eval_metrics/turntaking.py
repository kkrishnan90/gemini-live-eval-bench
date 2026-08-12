"""Turn-Taking metric (spec §9.4) and Response Latency diagnostic (§9.7).

Entirely timestamp-based on the playback clock — never ``turn_complete``
arrival. Latency per turn is ``agent_start_ms − user_end_ms`` (playout
truth). ``starved_ms`` is never subtracted here: the bus reports
``agent_speech_start`` at the first *played* sample and accounts starvation
separately on ``agent_speech_end``, so bench-induced gaps are already
excluded from the response-latency window by construction.

Per-turn routing (priority order; turn 0 / turns without user speech are
unscored — the greeting has no response-latency semantics):

1. ``no_response`` — user spoke, agent never did: fixed penalty score
   (default 0.0). This is how "agent went silent" enters the score.
2. ``agent_interrupted`` — the agent barged into the user
   (``likely_cut_off_by_assistant``): scored on overlap duration
   (full ≤120 ms, zero ≥1500 ms, linear between; mean over barge-ins),
   times ``barge_in_decay ** (k − 1)`` for ``k`` barge-ins in the turn.
3. ``user_interrupted`` — the user barged into the agent
   (``likely_cut_off_by_user``): a LEGITIMATE user behavior, so the turn is
   **not** penalized for being interrupted (score 1.0). Documented
   simplification vs spec §9.4 (which scores agent yield latency — bus
   flush time is not observable at this layer): if the agent *restarted*
   within ``restart_window_ms`` of the flush while user speech was still
   open (``TurnRecord.post_interrupt_restart_gap_ms``), the turn takes
   ``restart_penalty_score`` (default 0.5). Both knobs are configurable.
4. ``tool`` — ≥1 tool_call timestamped between user_end and agent_start:
   lenient latency curve (full ≤3000 ms, zero ≥10000 ms). Agent filler
   speech before the tool call routes the turn as plain — matching the
   spec's "filler speech is the response" stance.
5. ``plain`` — everything else: latency curve full ≤1000 ms, zero ≥5000 ms.

Per-trial score = weighted mean over routed turns (uniform class weights by
default), in [0, 1]. Pure functions; no clock, no I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

from .trace import Trace, TurnRecord

__all__ = [
    "TurnClass",
    "TurnScore",
    "TurnTakingConfig",
    "TurnTakingResult",
    "response_latency_stats",
    "turn_taking",
]


class TurnClass(StrEnum):
    PLAIN = "plain"
    TOOL = "tool"
    AGENT_INTERRUPTED = "agent_interrupted"
    USER_INTERRUPTED = "user_interrupted"
    NO_RESPONSE = "no_response"


def _default_weights() -> dict[str, float]:
    return {c.value: 1.0 for c in TurnClass}


@dataclass(frozen=True)
class TurnTakingConfig:
    """Spec §9.4 defaults; every knob user-overridable."""

    plain_full_ms: float = 1000.0
    plain_zero_ms: float = 5000.0
    tool_full_ms: float = 3000.0
    tool_zero_ms: float = 10000.0
    no_response_score: float = 0.0
    overlap_full_ms: float = 120.0
    overlap_zero_ms: float = 1500.0
    barge_in_decay: float = 0.8
    restart_window_ms: float = 300.0
    restart_penalty_score: float = 0.5
    class_weights: dict[str, float] = field(default_factory=_default_weights)


def _piecewise(value_ms: float, full_ms: float, zero_ms: float) -> float:
    """Piecewise-linear credit: 1.0 at ≤full, 0.0 at ≥zero, linear between."""
    if value_ms <= full_ms:
        return 1.0
    if value_ms >= zero_ms:
        return 0.0
    return (zero_ms - value_ms) / (zero_ms - full_ms)


@dataclass
class TurnScore:
    index: int
    turn_class: str
    score: float
    latency_ms: float | None = None
    overlaps_ms: list[float] = field(default_factory=list)
    barge_ins: int = 0
    restart_penalized: bool = False

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "turn_class": self.turn_class,
            "score": self.score,
            "latency_ms": self.latency_ms,
            "overlaps_ms": list(self.overlaps_ms),
            "barge_ins": self.barge_ins,
            "restart_penalized": self.restart_penalized,
        }


@dataclass
class TurnTakingResult:
    per_turn: list[TurnScore]
    score: float | None  # None when no scoreable turns

    def to_dict(self) -> dict:
        return {"score": self.score, "per_turn": [t.to_dict() for t in self.per_turn]}


def _latency_ms(turn: TurnRecord) -> float | None:
    if turn.user_end_ms is None or turn.agent_start_ms is None:
        return None
    return max(0.0, turn.agent_start_ms - turn.user_end_ms)


def _is_tool_turn(turn: TurnRecord) -> bool:
    """≥1 tool_call between user_end and agent_start (the response window)."""
    if turn.user_end_ms is None or turn.agent_start_ms is None:
        return False
    lo, hi = min(turn.user_end_ms, turn.agent_start_ms), max(turn.user_end_ms, turn.agent_start_ms)
    return any(lo <= tc.timestamp_ms <= hi for tc in turn.tool_calls)


def _score_turn(turn: TurnRecord, cfg: TurnTakingConfig) -> TurnScore:
    if turn.agent_start_ms is None:
        return TurnScore(turn.index, TurnClass.NO_RESPONSE.value, cfg.no_response_score)

    if turn.likely_cut_off_by_assistant:
        overlaps = list(turn.barge_in_overlaps_ms) or [0.0]
        k = len(overlaps)
        base = sum(_piecewise(o, cfg.overlap_full_ms, cfg.overlap_zero_ms) for o in overlaps) / k
        score = base * cfg.barge_in_decay ** (k - 1)
        return TurnScore(
            turn.index,
            TurnClass.AGENT_INTERRUPTED.value,
            score,
            overlaps_ms=overlaps,
            barge_ins=k,
        )

    if turn.likely_cut_off_by_user:
        gap = turn.post_interrupt_restart_gap_ms
        penalized = gap is not None and gap < cfg.restart_window_ms
        score = cfg.restart_penalty_score if penalized else 1.0
        return TurnScore(
            turn.index,
            TurnClass.USER_INTERRUPTED.value,
            score,
            latency_ms=_latency_ms(turn),
            restart_penalized=penalized,
        )

    latency = _latency_ms(turn)
    assert latency is not None  # agent_start present, user_end present for scored turns
    if _is_tool_turn(turn):
        return TurnScore(
            turn.index,
            TurnClass.TOOL.value,
            _piecewise(latency, cfg.tool_full_ms, cfg.tool_zero_ms),
            latency_ms=latency,
        )
    return TurnScore(
        turn.index,
        TurnClass.PLAIN.value,
        _piecewise(latency, cfg.plain_full_ms, cfg.plain_zero_ms),
        latency_ms=latency,
    )


def _scoreable(turn: TurnRecord) -> bool:
    """Turn 0 (greeting) and turns without user speech are unscored."""
    return turn.index > 0 and turn.user_start_ms is not None and turn.user_end_ms is not None


def turn_taking(trace: Trace, cfg: TurnTakingConfig | None = None) -> TurnTakingResult:
    """Score a trace per §9.4; weighted mean over routed turns, in [0, 1]."""
    cfg = cfg or TurnTakingConfig()
    per_turn = [_score_turn(t, cfg) for t in trace.turns if _scoreable(t)]
    if not per_turn:
        return TurnTakingResult(per_turn=[], score=None)
    weights = [cfg.class_weights.get(t.turn_class, 1.0) for t in per_turn]
    total = sum(weights)
    score = sum(w * t.score for w, t in zip(weights, per_turn, strict=True)) / total
    return TurnTakingResult(per_turn=per_turn, score=score)


# ---------------------------------------------------------------------------
# Response Latency diagnostic (§9.7)
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolation percentile (numpy 'linear'); p in [0, 1]."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def response_latency_stats(trace: Trace) -> dict[str, dict[str, float | int]]:
    """Raw latency distributions behind Turn-Taking: mean/p50/p95 per class.

    Classes are ``plain`` vs ``tool`` (per §9.7); every turn with a
    computable latency is included regardless of interruption flags. Classes
    with no samples are omitted.
    """
    buckets: dict[str, list[float]] = {}
    for turn in trace.turns:
        if not _scoreable(turn):
            continue
        latency = _latency_ms(turn)
        if latency is None:
            continue
        key = TurnClass.TOOL.value if _is_tool_turn(turn) else TurnClass.PLAIN.value
        buckets.setdefault(key, []).append(latency)
    stats: dict[str, dict[str, float | int]] = {}
    for key, vals in sorted(buckets.items()):
        vals.sort()
        stats[key] = {
            "count": len(vals),
            "mean": sum(vals) / len(vals),
            "p50": _percentile(vals, 0.50),
            "p95": _percentile(vals, 0.95),
        }
    return stats
