"""Latency report (5.3): per-class stats, decomposition, honest Nones."""

from pathlib import Path

from eval_metrics import latency_report, load_audit_events

FIXTURES = Path(__file__).parent / "fixtures"
SYNTHETIC_DIR = FIXTURES / "synthetic_overlap"
LIVE_DIR = FIXTURES / "live_trial"

# Synthetic fixture hand-computation (see fixtures/synthetic_overlap/):
#
# Turn 1 (tool turn):
#   user_end = 4000, agent playout start = 7000     -> first_audio_gap = 3000
#   tool_call at 5000 in [4000, 7000]               -> class "tool"
#   first textual output_transcription in window
#   [4000, agent_end 9000] is at 6500               -> generation gap = 6500-4000 = 2500
#                                                   -> playout buffer delay = 7000-6500 = 500
#   (the greeting utterance at t=100 must NOT be picked up: outside the window)
# Turn 2 (agent barges in):
#   user_end = 14000, agent start = 12000           -> raw first_audio_gap = -2000 (barge-in)
#   per-class stats clamp at 0 (turn-taking convention) -> plain bucket gets 0.0
#   no output_transcription rows in [14000, 15000]  -> generation fields stay None


def test_synthetic_per_class_stats(synthetic_trace):
    report = latency_report(synthetic_trace)
    assert report.per_class["tool"] == {"count": 1, "mean": 3000.0, "p50": 3000.0, "p95": 3000.0}
    assert report.per_class["plain"] == {"count": 1, "mean": 0.0, "p50": 0.0, "p95": 0.0}


def test_synthetic_decomposition(synthetic_trace):
    audit = load_audit_events(SYNTHETIC_DIR / "audit_log.jsonl")
    report = latency_report(synthetic_trace, audit)
    rows = {r.index: r for r in report.per_turn}
    assert set(rows) == {1, 2}

    t1 = rows[1]
    assert t1.turn_class == "tool"
    assert t1.first_audio_gap_ms == 3000.0
    assert t1.generation_first_byte_gap_ms == 2500.0
    assert t1.playout_buffer_delay_ms == 500.0

    t2 = rows[2]
    assert t2.turn_class == "plain"
    assert t2.first_audio_gap_ms == -2000.0  # raw signed gap: agent barged in


def test_nones_stay_none_without_audit_evidence(synthetic_trace):
    # Turn 2 has no textual output fragment in its window: no fabricated numbers.
    audit = load_audit_events(SYNTHETIC_DIR / "audit_log.jsonl")
    t2 = {r.index: r for r in latency_report(synthetic_trace, audit).per_turn}[2]
    assert t2.generation_first_byte_gap_ms is None
    assert t2.playout_buffer_delay_ms is None

    # Without audit events at all, every generation field stays None.
    for row in latency_report(synthetic_trace).per_turn:
        assert row.generation_first_byte_gap_ms is None
        assert row.playout_buffer_delay_ms is None


def test_live_trial_decomposition(live_trace):
    audit = load_audit_events(LIVE_DIR / "audit_log.jsonl")
    report = latency_report(live_trace, audit)
    rows = {r.index: r for r in report.per_turn}
    assert set(rows) == {1, 2, 3}

    # Turn 1: user_end 23135.596..., first textual output fragment 24882.317...,
    # playout start 24937.583... — the empty finished-only row at 24233 and the
    # usage row must NOT be used as the generation proxy.
    t1 = rows[1]
    assert t1.turn_class == "tool"
    assert t1.first_audio_gap_ms is not None and 1800 < t1.first_audio_gap_ms < 1803
    assert t1.generation_first_byte_gap_ms is not None
    assert 1746 < t1.generation_first_byte_gap_ms < 1747
    assert t1.playout_buffer_delay_ms is not None and 55 < t1.playout_buffer_delay_ms < 56

    # Turn 3: the sanitized audit log is truncated before turn 3's output
    # fragments — generation timing is unknown, so it stays None.
    t3 = rows[3]
    assert t3.first_audio_gap_ms is not None and t3.first_audio_gap_ms > 0
    assert t3.generation_first_byte_gap_ms is None
    assert t3.playout_buffer_delay_ms is None


def test_resumed_flag_passthrough(synthetic_trace):
    assert latency_report(synthetic_trace).resumed is False
    report = latency_report(synthetic_trace, resumed=True)
    assert report.resumed is True
    assert report.to_dict()["resumed"] is True
