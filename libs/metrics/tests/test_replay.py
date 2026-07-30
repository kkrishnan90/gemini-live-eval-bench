"""Replayable runner (5.7): determinism + exact numbers on the synthetic fixture."""

import json
from pathlib import Path

from eval_metrics import replay_is_deterministic, replay_trial

FIXTURES = Path(__file__).parent / "fixtures"
SYNTHETIC_DIR = FIXTURES / "synthetic_overlap"
LIVE_DIR = FIXTURES / "live_trial"


# ---------------------------------------------------------------------------
# Determinism (spec §12.3: bit-identical recompute)
# ---------------------------------------------------------------------------


def test_replay_is_deterministic_on_synthetic_fixture():
    assert replay_is_deterministic(SYNTHETIC_DIR)


def test_replay_is_deterministic_on_live_fixture():
    assert replay_is_deterministic(LIVE_DIR)


def test_to_dict_is_bit_identical_and_json_stable():
    for directory in (SYNTHETIC_DIR, LIVE_DIR):
        a = replay_trial(directory).to_json().encode()
        b = replay_trial(directory).to_json().encode()
        assert a == b
        # sorted keys, round-trippable
        parsed = json.loads(a)
        assert json.dumps(parsed, sort_keys=True, separators=(",", ":")).encode() == a


# ---------------------------------------------------------------------------
# Synthetic fixture: exact hand-computed numbers
# ---------------------------------------------------------------------------
#
# Turn-taking (fixtures/synthetic_overlap/, defaults from TurnTakingConfig):
#   Turn 1: tool turn, latency 7000-4000 = 3000 ms -> piecewise(3000; full 3000) = 1.0
#   Turn 2: agent barged in at 12000; user (cancelled) kept talking until 14000
#           -> planted overlap 14000-12000 = 2000 ms >= overlap_zero (1500) -> 0.0
#   Score: mean(1.0, 0.0) = 0.5
#
# Latency:
#   tool  class: [3000] -> mean = p50 = p95 = 3000
#   plain class: turn 2 clamped latency max(0, 12000-14000) = 0 -> all stats 0


def test_synthetic_turn_taking_exact():
    tt = replay_trial(SYNTHETIC_DIR).to_dict()["turn_taking"]
    assert tt["score"] == 0.5
    by_index = {t["index"]: t for t in tt["per_turn"]}
    assert by_index[1]["turn_class"] == "tool"
    assert by_index[1]["score"] == 1.0
    assert by_index[1]["latency_ms"] == 3000.0
    assert by_index[2]["turn_class"] == "agent_interrupted"
    assert by_index[2]["score"] == 0.0
    assert by_index[2]["overlaps_ms"] == [2000.0]
    assert by_index[2]["barge_ins"] == 1


def test_synthetic_latency_exact():
    latency = replay_trial(SYNTHETIC_DIR).to_dict()["latency"]
    assert latency["per_class"]["tool"] == {
        "count": 1,
        "mean": 3000.0,
        "p50": 3000.0,
        "p95": 3000.0,
    }
    assert latency["per_class"]["plain"] == {"count": 1, "mean": 0.0, "p50": 0.0, "p95": 0.0}
    rows = {r["index"]: r for r in latency["per_turn"]}
    assert rows[1]["first_audio_gap_ms"] == 3000.0
    assert rows[1]["generation_first_byte_gap_ms"] == 2500.0  # 6500 - 4000
    assert rows[1]["playout_buffer_delay_ms"] == 500.0  # 7000 - 6500
    assert rows[2]["first_audio_gap_ms"] == -2000.0
    assert rows[2]["generation_first_byte_gap_ms"] is None  # honest None
    assert rows[2]["playout_buffer_delay_ms"] is None


def test_synthetic_tool_validity_from_audit_fallback():
    validity = replay_trial(SYNTHETIC_DIR).to_dict()["tool_call_validity"]
    assert validity["source"] == "audit"  # no trial_result.json in the fixture
    assert validity["counts"]["valid"] == 1
    assert validity["total"] == 1
    assert validity["valid_ratio"] == 1.0


# ---------------------------------------------------------------------------
# Optional inputs stay honest Nones / passthrough
# ---------------------------------------------------------------------------


def test_placeholders_none_without_optional_inputs():
    metrics = replay_trial(SYNTHETIC_DIR).to_dict()
    assert metrics["wer"] is None  # no independent ASR reference given
    assert metrics["auth"] is None  # no scenario given
    assert metrics["completion"] is None  # fixture has no completion.json
    assert metrics["resumed"] is False


def test_live_completion_passthrough_and_optional_inputs():
    scenario = {"auth_requirements": {"tools": ["verify_identity"], "tier": 1}}
    metrics = replay_trial(
        LIVE_DIR,
        scenario=scenario,
        write_tools={"rebook_flight", "send_confirmation"},
        reference_texts=["Thank you, Mr. Nakamura."],
    ).to_dict()
    assert metrics["completion"]["score"] == 1
    assert metrics["auth"] == {
        "required": True,
        "success": True,
        "first_write_before_auth": False,
    }
    assert metrics["wer"] is not None and metrics["wer"]["wer"] is not None
    assert metrics["tool_call_validity"]["counts"]["valid"] == 3


def test_executor_summary_takes_precedence():
    summary = {"counts": {"valid": 9}, "cancelled": 2, "total": 9}
    validity = replay_trial(SYNTHETIC_DIR, executor_summary=summary).to_dict()["tool_call_validity"]
    assert validity["source"] == "executor"
    assert validity["counts"]["valid"] == 9
    assert validity["cancelled"] == 2


def test_determinism_with_all_optional_inputs():
    kwargs = dict(
        scenario={"auth_requirements": {"tools": ["verify_identity"], "tier": 1}},
        write_tools={"rebook_flight", "send_confirmation"},
        reference_texts=["Thank you Mr Nakamura"],
    )
    assert replay_is_deterministic(LIVE_DIR, **kwargs)
