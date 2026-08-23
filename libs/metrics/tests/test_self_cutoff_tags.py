"""G4: full EVA interruption-tag set, incl. self-truncation variant.

Audits that the trace builder emits all five tags:

* ``[user interrupts]`` / ``[likely cut off by user]`` — caller barges agent
* ``[assistant interrupts]`` / ``[likely cut off by assistant]`` — agent barges caller
* ``[speaker likely cut itself off]`` — utterance ends <150 ms after start,
  or is flushed with no opposite-side speech inside it
"""

from conftest import trace_from_fixture
from eval_metrics import INTERRUPTION_TAGS, build_trace
from eval_schemas import AuditEvent, BusEvent

SELF_TAG = "[speaker likely cut itself off]"


def bus(ts: float, etype: str, **extra) -> BusEvent:
    return BusEvent.model_validate({"timestamp_ms": ts, "type": etype, **extra})


def out_text(ts: float, text: str) -> AuditEvent:
    return AuditEvent.model_validate(
        {"timestamp_ms": ts, "type": "output_transcription", "text": text, "finished": True}
    )


class TestAgentSelfCutoff:
    def test_flush_without_barger(self):
        events = [bus(0, "agent_speech_start"), bus(500, "interrupted",
                                                     played_ms=500, unplayed_ms=1500)]
        audit_events = [out_text(10, "Sure thing, let me just look that up for you.")]
        trace = build_trace(events, audit_events)
        assert "[likely cut off by user]" not in trace.to_text()
        assert SELF_TAG in trace.to_text()
        seg = trace.turn(0).agent_segments[0]
        assert seg.self_cut_off is True and seg.interrupted and seg.cut_by_user is False
        assert trace.turn(0).likely_cut_off_by_user is False

    def test_utterance_shorter_than_150ms(self):
        # Two segments: a 100 ms blip (self-cut) then a normal one (not).
        events = [
            bus(0, "agent_speech_start"),
            bus(100, "agent_speech_end", duration_ms=100, starved_ms=0),
            bus(1000, "agent_speech_start"),
            bus(2000, "agent_speech_end", duration_ms=1000, starved_ms=0),
        ]
        audit_events = [
            out_text(5, "Uh—"),
            out_text(1005, "Sorry about that. How can I help?"),
        ]
        trace = build_trace(events, audit_events)
        text = trace.to_text()
        assert "Uh— [speaker likely cut itself off]" in text
        assert "Sorry about that. How can I help? [likely cut off by user]" not in text
        assert text.count(SELF_TAG) == 1  # the normal-length segment stays untagged


class TestUserSelfCutoff:
    def test_cancelled_without_agent_barge(self):
        events = [
            bus(1000, "user_speech_start", turn_index=1),
            bus(1100, "user_speech", text="So I was thinking maybe we could", turn_index=1),
            bus(2000, "user_speech_end", cancelled=True, sent_ms=1000, turn_index=1),
            bus(3000, "user_speech_start", turn_index=2),  # agent never spoke inside
            bus(3100, "user_speech", text="Never mind.", turn_index=2),
            bus(3500, "user_speech_end", sent_ms=400, turn_index=2),
        ]
        trace = build_trace(events, [])
        text = trace.to_text()
        # Only the flushed mid-sentence utterance is self-truncated; the
        # completed follow-up (not cancelled, >150 ms) stays clean.
        assert text.count(SELF_TAG) == 1
        assert "we could [speaker likely cut itself off]" in text
        assert "[likely cut off by assistant]" not in text
        assert trace.turn(1).user_segments[0].self_cut_off is True

    def test_cancelled_with_agent_barge_gets_assistant_tag_not_self(self):
        trace = trace_from_fixture("agent_interrupt")
        text = trace.to_text()
        assert "[likely cut off by assistant]" in text
        assert SELF_TAG not in text


class TestNegativeControls:
    def test_legacy_fixtures_never_tag_self_cutoff(self):
        for name in ("conv", "merge", "noise"):
            assert SELF_TAG not in trace_from_fixture(name).to_text(), name


class TestFullTagSetAudit:
    def test_all_five_tags_emitted_in_one_trace(self):
        """One timeline containing every EVA interruption tag."""
        events = [
            bus(0, "agent_speech_start"),  # greeting...
            bus(100, "user_speech_start", turn_index=1),  # ...barged by caller
            bus(120, "user_speech", text="Hi, quick question.", turn_index=1),
            bus(500, "interrupted", played_ms=500, unplayed_ms=1500),
            bus(700, "user_speech_end", sent_ms=600, turn_index=1),
            bus(1200, "user_speech_start", turn_index=2),
            bus(1250, "user_speech", text="What time does my flight leave", turn_index=2),
            bus(1500, "agent_speech_start"),  # agent barges into the caller
            bus(2000, "user_speech_end", cancelled=True, sent_ms=800, turn_index=2),
            bus(2200, "agent_speech_end", duration_ms=700, starved_ms=0),
            bus(3000, "user_speech_start", turn_index=3),
            bus(3050, "user_speech", text="Okay okay fine whatever.", turn_index=3),
            bus(3200, "user_speech_end", cancelled=True, sent_ms=200, turn_index=3),
            bus(4000, "agent_speech_start"),
            bus(4080, "agent_speech_end", duration_ms=80, starved_ms=0),  # too short
        ]
        audit_events = [
            out_text(5, "Hello there welcome how can I help you today."),
            out_text(1510, "Let me check that for you right now."),
            out_text(4005, "Mm."),
        ]
        trace = build_trace(events, audit_events)
        text = trace.to_text()

        # Turn structure survived the murmurs/barge-ins.
        assert [t.index for t in trace.turns] == [0, 1, 2]
        found = {tag for tag in INTERRUPTION_TAGS if tag in text}
        assert found == set(INTERRUPTION_TAGS)
        # Barge-in tags landed on the right sides.
        assert "[turn 0] agent:" in text and "[user interrupts]" in text
        assert "[assistant interrupts]" in text
        # Self-cutoffs: flushed-without-barger agent + cancelled-no-barge user.
        assert text.count(SELF_TAG) == 2
