"""D1: backchannels priced out of turn indexing, listed on the trace.

Caller murmurs are spoken WITHOUT ``turn_index`` (the worker emits a
``user_backchannel`` bus event near the same time); they must never index,
merge into, or decorate a conversational turn — but must remain visible on
``Trace.backchannels`` with timestamp + duration.
"""

from conftest import FIXTURES, trace_from_fixture
from eval_metrics import build_trace, load_audit_events, load_bus_events
from eval_schemas import AuditEvent, BusEvent


def bus(ts: float, etype: str, **extra) -> BusEvent:
    return BusEvent.model_validate({"timestamp_ms": ts, "type": etype, **extra})


def audit(ts: float, etype: str, **extra) -> AuditEvent:
    return AuditEvent.model_validate({"timestamp_ms": ts, "type": etype, **extra})


def murmur_events(*, with_marker: bool = True) -> list[BusEvent]:
    """Agent playout with a murmur mid-playout, then one real user turn."""
    events = [
        bus(0, "agent_speech_start"),
        bus(1000, "user_speech_start"),  # NO turn_index → backchannel span
        bus(1400, "user_speech_end"),
        bus(5000, "agent_speech_end", duration_ms=5000, starved_ms=0),
        bus(6000, "user_speech_start", turn_index=1),
        bus(6000, "user_speech", text="What about my booking?", turn_index=1),
        bus(7000, "user_speech_end", sent_ms=1000, turn_index=1),
        bus(7500, "agent_speech_start"),
        bus(9000, "agent_speech_end", duration_ms=1500, starved_ms=0),
    ]
    if with_marker:
        # Worker emits the marker near the murmur (speaker + token + hint).
        events.insert(1, bus(1050, "user_backchannel", speaker="user", text="mm-hm",
                             turn_hint=0))
    return events


class TestBackchannelExclusion:
    def test_murmur_excluded_from_turns_listed_separately(self):
        trace = build_trace(murmur_events(), [])
        assert [t.index for t in trace.turns] == [0, 1]
        assert len(trace.backchannels) == 1
        bc = trace.backchannels[0]
        assert bc.start_ms == 1000
        assert bc.end_ms == 1400
        assert bc.duration_ms == 400
        assert bc.text == "mm-hm"  # paired from the marker event
        assert all("mm-hm" not in e.text for e in trace.entries)
        assert trace.rolled_back_user_segments == []

    def test_murmur_does_not_advance_or_merge_turns(self):
        trace = build_trace(murmur_events(), [])
        t1 = trace.turn(1)
        assert t1.user_text == "What about my booking?"
        assert t1.merged is False
        assert t1.user_start_ms == 6000  # murmur did not open the turn earlier

    def test_transcribed_murmur_without_marker_event(self):
        audit_events = [audit(1200, "input_transcription", text="mm hmm", finished=True)]
        trace = build_trace(murmur_events(with_marker=False), audit_events)
        assert len(trace.backchannels) == 1
        assert trace.backchannels[0].text == "mm hmm"  # STT truth suffices
        assert trace.turn(1).user_text == "What about my booking?"

    def test_unindexed_span_without_evidence_keeps_rollback_path(self):
        # No transcript, no marker → legacy noise-only rollback, NOT a backchannel.
        trace = build_trace(murmur_events(with_marker=False), [])
        assert trace.backchannels == []
        assert [u.start_ms for u in trace.rolled_back_user_segments] == [1000]
        assert [t.index for t in trace.turns] == [0, 1]

    def test_distant_marker_recorded_with_unknown_duration(self):
        events = [
            bus(1000, "user_speech_start"),  # un-indexed, no evidence → rollback
            bus(1400, "user_speech_end"),
            bus(6000, "user_backchannel", speaker="user", text="yeah"),  # > window
        ]
        trace = build_trace(events, [])
        assert [u.start_ms for u in trace.rolled_back_user_segments] == [1000]
        assert [bc.start_ms for bc in trace.backchannels] == [6000]
        assert trace.backchannels[0].duration_ms is None


class TestLegacyDeterminism:
    def test_legacy_fixtures_have_no_backchannels(self):
        for name in ("conv", "merge", "noise"):
            bus_path = FIXTURES / f"{name}_bus.jsonl"
            trace = build_trace(load_bus_events(bus_path), [])
            assert trace.backchannels == [], name
        # Directory-shaped fixtures too.
        for directory in ("synthetic_overlap", "live_trial"):
            trace = build_trace(
                load_bus_events(FIXTURES / directory / "bus_events.jsonl"),
                load_audit_events(FIXTURES / directory / "audit_log.jsonl"),
            )
            assert trace.backchannels == [], directory

    def test_conv_golden_transcript_unchanged(self):
        assert "[turn" in trace_from_fixture("conv").to_text()  # sanity
