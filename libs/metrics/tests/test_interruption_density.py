"""F5: interruption_density — yields + caller barge-ins + backchannels/min."""

from eval_metrics import interruption_counts, interruption_density
from eval_schemas import BusEvent


def bus(ts: float, etype: str, **extra) -> BusEvent:
    return BusEvent.model_validate({"timestamp_ms": ts, "type": etype, **extra})


class TestCounts:
    def test_yields_are_interrupted_events(self):
        events = [
            bus(0, "agent_speech_start"),
            bus(500, "interrupted", played_ms=500, unplayed_ms=700),
            bus(1000, "agent_speech_start"),  # restart
            bus(1200, "interrupted", played_ms=200, unplayed_ms=0),
        ]
        counts = interruption_counts(events)
        assert counts["yields"] == 2
        assert counts["caller_barge_ins"] == 0
        assert counts["backchannels"] == 0

    def test_turn_indexed_start_inside_playout_is_barge_in(self):
        events = [
            bus(0, "agent_speech_start"),
            bus(500, "user_speech_start", turn_index=1),  # caller talks over
            bus(800, "interrupted", played_ms=800, unplayed_ms=400),
            bus(900, "user_speech_end", sent_ms=400, turn_index=1),
        ]
        counts = interruption_counts(events)
        assert counts["caller_barge_ins"] == 1
        assert counts["yields"] == 1

    def test_backchannel_never_double_counted_as_barge_in(self):
        # Murmur during agent playout: un-indexed span + marker event.
        events = [
            bus(0, "agent_speech_start"),
            bus(500, "user_speech_start"),  # NO turn_index
            bus(520, "user_backchannel", speaker="user", text="mm-hm"),
            bus(700, "user_speech_end"),
            bus(1000, "agent_speech_end", duration_ms=1000, starved_ms=0),
        ]
        counts = interruption_counts(events)
        assert counts["backchannels"] == 1
        assert counts["caller_barge_ins"] == 0
        assert counts["yields"] == 0

    def test_user_speech_after_playout_closed_is_not_a_barge_in(self):
        events = [
            bus(0, "agent_speech_start"),
            bus(500, "agent_speech_end", duration_ms=500, starved_ms=0),
            bus(600, "user_speech_start", turn_index=1),
            bus(900, "user_speech_end", sent_ms=300, turn_index=1),
        ]
        assert interruption_counts(events)["caller_barge_ins"] == 0

    def test_unsorted_input_same_result(self):
        events = [
            bus(500, "user_speech_start", turn_index=1),
            bus(0, "agent_speech_start"),
            bus(800, "interrupted", played_ms=800, unplayed_ms=0),
        ]
        assert interruption_counts(events)["caller_barge_ins"] == 1


class TestDensity:
    def test_per_minute_math(self):
        events = [
            bus(0, "agent_speech_start"),
            bus(100, "user_speech_start", turn_index=1),
            bus(200, "interrupted", played_ms=200, unplayed_ms=0),
            bus(300, "user_backchannel", speaker="user", text="yeah"),
        ]
        # 3 interruptions over 60 s -> 3.0/min; over 30 s -> 6.0/min.
        assert interruption_density(events, 60_000.0) == 3.0
        assert interruption_density(events, 30_000.0) == 6.0

    def test_zero_or_negative_duration_is_zero(self):
        assert interruption_density([], 0.0) == 0.0
        assert interruption_density([bus(0, "interrupted")], -5.0) == 0.0

    def test_empty_events_are_zero(self):
        assert interruption_density([], 60_000.0) == 0.0
