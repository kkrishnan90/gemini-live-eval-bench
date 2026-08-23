"""Trace builder tests against hand-computed golden fixtures (spec §7.5)."""

from conftest import FIXTURES, trace_from_fixture
from eval_metrics import build_trace, load_audit_events, load_bus_events


class TestLoaders:
    def test_bus_loader_sorts_by_timestamp(self):
        events = load_bus_events(FIXTURES / "conv_bus.jsonl")
        assert [e.timestamp_ms for e in events] == sorted(e.timestamp_ms for e in events)
        assert events[0].type == "agent_speech_start"

    def test_audit_loader_sorts_by_timestamp(self):
        events = load_audit_events(FIXTURES / "conv_audit.jsonl")
        assert [e.timestamp_ms for e in events] == sorted(e.timestamp_ms for e in events)


class TestTurnIndexing:
    def test_turn_zero_greeting(self, conv_trace):
        t0 = conv_trace.turn(0)
        assert t0.user_start_ms is None
        assert t0.agent_start_ms == 0
        assert t0.agent_end_ms == 1500
        assert t0.agent_text == "Hello, how can I help?"

    def test_three_turn_indexing(self, conv_trace):
        assert [t.index for t in conv_trace.turns] == [0, 1, 2, 3]
        t1, t2, t3 = conv_trace.turn(1), conv_trace.turn(2), conv_trace.turn(3)
        assert (t1.user_start_ms, t1.user_end_ms) == (2000, 3800)
        assert (t2.user_start_ms, t2.user_end_ms) == (8000, 9000)
        assert (t3.user_start_ms, t3.user_end_ms) == (12000, 13000)
        assert t1.agent_start_ms == 4800
        assert t3.agent_start_ms == 14200
        assert not any(t.merged for t in conv_trace.turns)

    def test_transcript_sources(self, conv_trace):
        # user text from input_transcription (wins over intended bus text)
        assert conv_trace.turn(3).user_text == "Actually make it ten a m."
        # assistant text from output_transcription, incl. late fragment held
        # against the interrupted utterance (arrives after the barge-in)
        assert conv_trace.turn(2).agent_text == "It departs at 9 am sharp."
        assert conv_trace.turn(1).agent_text == "Your booking is confirmed for Friday."

    def test_authored_source_isolated_from_corrupted_input_transcription(self):
        trace = build_trace(
            load_bus_events(FIXTURES / "conv_bus.jsonl"),
            load_audit_events(FIXTURES / "conv_audit.jsonl"),
            user_text_source="authored",
        )
        # The authored bus event says "10 am" while the agent-heard
        # transcription says "ten a m.". Behavioral validation must see the
        # former; ordinary scoring continues to use the latter by default.
        assert trace.turn(3).user_text == "Actually make it 10 am."
        assert trace.turn(3).user_segments[0].transcript_text == "Actually make it ten a m."
        assert trace.turn(3).agent_text == "Sure, changed to 10 am. Goodbye."

    def test_starved_ms_accumulates_on_turn(self, conv_trace):
        assert conv_trace.turn(1).starved_ms == 40

    def test_merge_when_agent_has_not_spoken(self):
        trace = trace_from_fixture("merge")
        assert [t.index for t in trace.turns] == [1]
        t1 = trace.turn(1)
        assert t1.merged is True
        assert (t1.user_start_ms, t1.user_end_ms) == (0, 4000)
        assert t1.user_text == "Hello? Are you there?"
        assert t1.agent_start_ms == 5000
        assert len(t1.user_segments) == 2
        assert t1.user_segments[1].merged is True

    def test_noise_only_rollback(self):
        trace = trace_from_fixture("noise")
        assert [t.index for t in trace.turns] == [0, 1]
        assert trace.turn(1).user_start_ms == 4000  # noise segment consumed no index
        assert len(trace.rolled_back_user_segments) == 1
        assert trace.rolled_back_user_segments[0].start_ms == 2000
        assert all(e.kind != "user" or e.timestamp_ms != 2000 for e in trace.entries)


class TestInterruptions:
    def test_user_interrupts_agent(self, conv_trace):
        t2 = conv_trace.turn(2)
        assert t2.likely_cut_off_by_user is True
        assert t2.post_interrupt_restart_gap_ms is None  # restart after user finished
        seg = t2.agent_segments[0]
        assert seg.interrupted is True
        assert (seg.played_ms, seg.unplayed_ms) == (2210, 1400)
        assert conv_trace.turn(3).likely_cut_off_by_user is False

    def test_assistant_interrupts_user(self):
        trace = trace_from_fixture("agent_interrupt")
        t1 = trace.turn(1)
        assert t1.likely_cut_off_by_assistant is True
        assert t1.barge_in_overlaps_ms == [810]  # 1810 - 1000
        assert t1.user_segments[0].cancelled is True

    def test_tool_interleave_ordering(self, conv_trace):
        turn1 = [e for e in conv_trace.entries if e.turn_index == 1]
        assert [e.kind for e in turn1] == ["user", "tool_call", "tool_response", "agent"]
        call = turn1[1]
        assert call.tool_name == "lookup_booking"
        assert call.payload == {"ref": "AB12"}
        rec = conv_trace.turn(1).tool_calls[0]
        assert rec.timestamp_ms == 4300
        assert rec.response == {"status": "found"}
        assert rec.response_timestamp_ms == 4600


class TestToText:
    def test_full_golden_transcript(self, conv_trace):
        assert conv_trace.to_text() == "\n".join(
            [
                "[turn 0] agent: Hello, how can I help?",
                "[turn 1] user: I want to check my booking.",
                '[turn 1] tool_call: lookup_booking({"ref": "AB12"})',
                '[turn 1] tool_response: lookup_booking -> {"status": "found"}',
                "[turn 1] agent: Your booking is confirmed for Friday.",
                "[turn 2] user: And what time does it leave?",
                "[turn 2] agent: It departs at 9 am sharp. [likely cut off by user]",
                "[turn 3] user: [user interrupts] Actually make it ten a m.",
                "[turn 3] agent: Sure, changed to 10 am. Goodbye.",
            ]
        )

    def test_assistant_interrupt_decorations(self):
        text = trace_from_fixture("agent_interrupt").to_text()
        assert "[assistant interrupts] Please just give me the booking code." in text
        assert "So about my flight tomorrow [likely cut off by assistant]" in text


def test_determinism_same_inputs_identical_trace():
    a = trace_from_fixture("conv")
    b = build_trace(
        load_bus_events(FIXTURES / "conv_bus.jsonl"),
        load_audit_events(FIXTURES / "conv_audit.jsonl"),
    )
    assert a.to_text() == b.to_text()
    assert [t.__dict__.keys() for t in a.turns] == [t.__dict__.keys() for t in b.turns]
