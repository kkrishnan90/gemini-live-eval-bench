"""eval-metrics: deterministic metrics for the Live Eval Bench.

Phase 5: the conversation-trace builder (spec §7.5), the Turn-Taking metric
(§9.4), the deterministic §9.7 diagnostics (Response Latency, Tool Call
Validity, STT WER, Authentication Success), and the replayable runner over
stored artifacts (§12.2 point 5).
"""

from .auth import authentication_success
from .interruptions import interruption_counts, interruption_density
from .latency import LatencyReport, TurnLatency, latency_report
from .realism_targets import REALISM_SUITE, SCORED_SUITE, TargetBand, evaluate
from .replay import TrialMetrics, replay_is_deterministic, replay_trial
from .toolvalidity import tool_call_validity
from .trace import (
    INTERRUPTION_TAGS,
    AgentSegment,
    Backchannel,
    ToolCallRecord,
    Trace,
    TraceEntry,
    TurnRecord,
    UserSegment,
    build_trace,
    has_turn_index,
    load_audit_events,
    load_bus_events,
)
from .turntaking import (
    TurnClass,
    TurnScore,
    TurnTakingConfig,
    TurnTakingResult,
    response_latency_stats,
    turn_taking,
)
from .wer import normalize_words, stt_transcribe_wav, transcript_divergence, wer

__all__ = [
    "INTERRUPTION_TAGS",
    "REALISM_SUITE",
    "SCORED_SUITE",
    "AgentSegment",
    "Backchannel",
    "LatencyReport",
    "TargetBand",
    "ToolCallRecord",
    "Trace",
    "TraceEntry",
    "TrialMetrics",
    "TurnClass",
    "TurnLatency",
    "TurnRecord",
    "TurnScore",
    "TurnTakingConfig",
    "TurnTakingResult",
    "UserSegment",
    "authentication_success",
    "build_trace",
    "evaluate",
    "has_turn_index",
    "interruption_counts",
    "interruption_density",
    "latency_report",
    "load_audit_events",
    "load_bus_events",
    "normalize_words",
    "replay_is_deterministic",
    "replay_trial",
    "response_latency_stats",
    "stt_transcribe_wav",
    "tool_call_validity",
    "transcript_divergence",
    "turn_taking",
    "wer",
]
