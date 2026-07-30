"""Turn-Taking metric tests: hand-built traces, hand-computed scores (§9.4/§9.7)."""

import json

import pytest
from conftest import trace_from_fixture
from eval_metrics import (
    Trace,
    TurnRecord,
    TurnTakingConfig,
    response_latency_stats,
    turn_taking,
)
from eval_metrics.trace import ToolCallRecord

CFG = TurnTakingConfig()


def plain_turn(index: int, latency_ms: float) -> TurnRecord:
    return TurnRecord(
        index=index, user_start_ms=0.0, user_end_ms=1000.0, agent_start_ms=1000.0 + latency_ms
    )


def tool_turn(index: int, latency_ms: float) -> TurnRecord:
    t = plain_turn(index, latency_ms)
    t.tool_calls = [
        ToolCallRecord(timestamp_ms=1000.0 + latency_ms / 2, tool_name="t", tool_call_id="c")
    ]
    return t


def no_response_turn(index: int) -> TurnRecord:
    return TurnRecord(index=index, user_start_ms=0.0, user_end_ms=1000.0)


def agent_interrupted_turn(index: int, overlaps: list[float]) -> TurnRecord:
    return TurnRecord(
        index=index,
        user_start_ms=0.0,
        user_end_ms=2000.0,
        agent_start_ms=500.0,
        likely_cut_off_by_assistant=True,
        barge_in_overlaps_ms=overlaps,
    )


def user_interrupted_turn(index: int, restart_gap_ms: float | None = None) -> TurnRecord:
    return TurnRecord(
        index=index,
        user_start_ms=0.0,
        user_end_ms=1000.0,
        agent_start_ms=1800.0,
        likely_cut_off_by_user=True,
        post_interrupt_restart_gap_ms=restart_gap_ms,
    )


def score_single(turn: TurnRecord) -> tuple[str, float]:
    result = turn_taking(Trace(turns=[turn]), CFG)
    (ts,) = result.per_turn
    return ts.turn_class, ts.score


class TestPlainCurve:
    @pytest.mark.parametrize(
        ("latency", "expected"), [(800, 1.0), (1000, 1.0), (3000, 0.5), (5000, 0.0), (6000, 0.0)]
    )
    def test_plain_latency_curve(self, latency, expected):
        klass, score = score_single(plain_turn(1, latency))
        assert klass == "plain"
        assert score == pytest.approx(expected)


class TestToolCurve:
    @pytest.mark.parametrize(("latency", "expected"), [(2500, 1.0), (6500, 0.5), (10000, 0.0)])
    def test_tool_latency_curve(self, latency, expected):
        klass, score = score_single(tool_turn(1, latency))
        assert klass == "tool"
        assert score == pytest.approx(expected)

    def test_tool_call_outside_response_window_routes_plain(self):
        t = plain_turn(1, 3000)
        t.tool_calls = [ToolCallRecord(timestamp_ms=500.0, tool_name="t", tool_call_id="c")]
        klass, score = score_single(t)
        assert klass == "plain"
        assert score == pytest.approx(0.5)


class TestNoResponse:
    def test_no_response_scores_zero(self):
        klass, score = score_single(no_response_turn(1))
        assert (klass, score) == ("no_response", 0.0)

    def test_no_response_drags_weighted_mean(self):
        trace = Trace(turns=[plain_turn(1, 800), no_response_turn(2)])
        assert turn_taking(trace, CFG).score == pytest.approx(0.5)


class TestAgentInterrupted:
    @pytest.mark.parametrize(
        ("overlap", "expected"), [(120, 1.0), (810, 0.5), (1500, 0.0), (50, 1.0), (2000, 0.0)]
    )
    def test_overlap_curve(self, overlap, expected):
        klass, score = score_single(agent_interrupted_turn(1, [overlap]))
        assert klass == "agent_interrupted"
        assert score == pytest.approx(expected)

    def test_two_barge_ins_apply_decay(self):
        # both at full credit: mean 1.0 x 0.8^(2-1) = 0.8
        klass, score = score_single(agent_interrupted_turn(1, [120, 100]))
        assert klass == "agent_interrupted"
        assert score == pytest.approx(0.8)


class TestUserInterrupted:
    def test_not_penalized(self):
        klass, score = score_single(user_interrupted_turn(1))
        assert (klass, score) == ("user_interrupted", 1.0)

    def test_restart_within_window_penalized(self):
        klass, score = score_single(user_interrupted_turn(1, restart_gap_ms=200))
        assert klass == "user_interrupted"
        assert score == pytest.approx(CFG.restart_penalty_score) == 0.5

    def test_restart_outside_window_not_penalized(self):
        _, score = score_single(user_interrupted_turn(1, restart_gap_ms=300))
        assert score == 1.0


class TestAggregation:
    def test_mixed_trace_weighted_mean(self):
        trace = Trace(
            turns=[
                TurnRecord(index=0, agent_start_ms=0.0, agent_end_ms=900.0),  # unscored
                plain_turn(1, 800),  # 1.0
                tool_turn(2, 6500),  # 0.5
                no_response_turn(3),  # 0.0
                agent_interrupted_turn(4, [810]),  # 0.5
                user_interrupted_turn(5),  # 1.0
            ]
        )
        result = turn_taking(trace, CFG)
        assert [t.turn_class for t in result.per_turn] == [
            "plain",
            "tool",
            "no_response",
            "agent_interrupted",
            "user_interrupted",
        ]
        assert result.score == pytest.approx((1.0 + 0.5 + 0.0 + 0.5 + 1.0) / 5, abs=1e-6)

    def test_class_weights_override(self):
        cfg = TurnTakingConfig(class_weights={"plain": 3.0, "no_response": 1.0})
        trace = Trace(turns=[plain_turn(1, 800), no_response_turn(2)])
        assert turn_taking(trace, cfg).score == pytest.approx(3.0 / 4.0)

    def test_empty_trace_has_none_score(self):
        result = turn_taking(Trace(), CFG)
        assert result.score is None
        assert result.per_turn == []

    def test_fixture_trace_end_to_end(self):
        # conv fixture: turn1 tool@1000ms->1.0, turn2 user_interrupted->1.0,
        # turn3 plain@1200ms->(5000-1200)/4000=0.95; mean = 2.95/3
        result = turn_taking(trace_from_fixture("conv"), CFG)
        assert [t.turn_class for t in result.per_turn] == ["tool", "user_interrupted", "plain"]
        assert result.score == pytest.approx(2.95 / 3, abs=1e-6)


class TestLatencyStats:
    def test_known_distribution(self):
        turns = [plain_turn(i + 1, ms) for i, ms in enumerate([500, 1000, 1500, 2000, 4000])]
        turns += [tool_turn(6, 2500), tool_turn(7, 6500)]
        stats = response_latency_stats(Trace(turns=turns))
        assert stats["plain"]["count"] == 5
        assert stats["plain"]["mean"] == pytest.approx(1800.0)
        assert stats["plain"]["p50"] == pytest.approx(1500.0)
        assert stats["plain"]["p95"] == pytest.approx(3600.0)  # pos 3.8 between 2000 and 4000
        assert stats["tool"]["count"] == 2
        assert stats["tool"]["mean"] == pytest.approx(4500.0)
        assert stats["tool"]["p50"] == pytest.approx(4500.0)
        assert stats["tool"]["p95"] == pytest.approx(6300.0)

    def test_no_response_turns_excluded(self):
        stats = response_latency_stats(Trace(turns=[no_response_turn(1)]))
        assert stats == {}


def test_determinism_json_roundtrip():
    r1 = turn_taking(trace_from_fixture("conv"), CFG)
    r2 = turn_taking(trace_from_fixture("conv"), CFG)
    assert json.dumps(r1.to_dict(), sort_keys=True) == json.dumps(r2.to_dict(), sort_keys=True)
    assert json.loads(json.dumps(r1.to_dict())) == r1.to_dict()
