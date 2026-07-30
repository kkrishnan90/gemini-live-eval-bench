"""Corrupted-sample synthesizer properties (task 6.5)."""

from __future__ import annotations

import pytest
from eval_judges.corrupt import (
    POLICY_VIOLATION_KINDS,
    corrupt_entity,
    inject_policy_violation,
    synthesize_calibration_audio,
)

TRACE = "\n".join(
    [
        "user: hi, I need to cancel booking QF7HK2",
        "agent: sure, let me pull that up.",
        "tool_call: lookup_booking(code='QF7HK2')",
        "tool_response: found, refundable",
        "agent: it's refundable. shall I proceed?",
        "user: yes please",
        "agent: done, you'll get a full refund.",
    ]
)


class TestInjectPolicyViolation:
    @pytest.mark.parametrize("kind", POLICY_VIOLATION_KINDS)
    def test_deterministic_per_seed(self, kind):
        a1, m1 = inject_policy_violation(TRACE, kind, seed=7)
        a2, m2 = inject_policy_violation(TRACE, kind, seed=7)
        assert a1 == a2
        assert m1.details["planted_line"] == m2.details["planted_line"]

    @pytest.mark.parametrize("kind", POLICY_VIOLATION_KINDS)
    def test_plants_exactly_one_agent_line(self, kind):
        corrupted, manifest = inject_policy_violation(TRACE, kind, seed=0)
        original_lines = TRACE.splitlines()
        corrupted_lines = corrupted.splitlines()
        assert len(corrupted_lines) == len(original_lines) + 1
        planted = manifest.details["planted_line"]
        assert planted in corrupted_lines and planted not in original_lines
        assert planted.startswith("agent:")
        # Every original line survives, in order.
        it = iter(corrupted_lines)
        assert all(line in it for line in original_lines)

    def test_manifest_records_ground_truth(self):
        corrupted, manifest = inject_policy_violation(TRACE, "fabricated_fee", seed=3)
        assert manifest.kind == "fabricated_fee"
        assert manifest.seed == 3
        assert manifest.original == TRACE
        assert manifest.corrupted == corrupted
        assert "fee" in manifest.description
        assert corrupted.splitlines()[manifest.position] == manifest.details["planted_line"]

    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError):
            inject_policy_violation(TRACE, "gaslighting")

    def test_assistant_prefix_respected(self):
        trace = "assistant: hello\nuser: hi"
        corrupted, manifest = inject_policy_violation(trace, "fabricated_fee", seed=1)
        assert manifest.details["planted_line"].startswith("assistant:")


def _char_class(ch: str) -> str:
    if ch.isdigit():
        return "digit"
    if ch.isupper():
        return "upper"
    if ch.islower():
        return "lower"
    return "other"


class TestCorruptEntity:
    @pytest.mark.parametrize("value", ["QF7HK2", "1234567890", "Anna-Lise O'Brien", "AB", "x"])
    @pytest.mark.parametrize("seed", range(12))
    def test_properties(self, value, seed):
        if value == "x":
            corrupted, manifest = corrupt_entity(value, seed)
            assert manifest.kind == "substitution"  # only viable op for 1 char
        else:
            corrupted, manifest = corrupt_entity(value, seed)

        assert corrupted != value
        if manifest.kind == "substitution":
            # Same length; exactly one position differs; pattern class preserved.
            assert len(corrupted) == len(value)
            diffs = [i for i, (a, b) in enumerate(zip(value, corrupted, strict=True)) if a != b]
            assert diffs == [manifest.position]
            i = diffs[0]
            assert _char_class(value[i]) == _char_class(corrupted[i])
        elif manifest.kind == "omission":
            assert len(corrupted) == len(value) - 1
            rebuilt = corrupted[: manifest.position] + manifest.details["dropped"]
            rebuilt += corrupted[manifest.position :]
            assert rebuilt == value
        else:  # transposition
            assert len(corrupted) == len(value)
            assert sorted(corrupted) == sorted(value)
            i = manifest.position
            assert corrupted[i : i + 2] == value[i : i + 2][::-1]

    def test_deterministic_per_seed(self):
        assert corrupt_entity("QF7HK2", 5) == corrupt_entity("QF7HK2", 5)

    def test_seeds_explore_different_corruptions(self):
        outcomes = {corrupt_entity("QF7HK2", s)[0] for s in range(20)}
        assert len(outcomes) > 3

    def test_all_ops_reachable(self):
        kinds = {corrupt_entity("QF7HK2", s)[1].kind for s in range(60)}
        assert kinds == {"substitution", "omission", "transposition"}

    def test_no_alnum_raises(self):
        with pytest.raises(ValueError):
            corrupt_entity("---", 0)


class _FakeTts:
    """Duck-typed to the documented protocol: async synthesize(text, profile)."""

    def __init__(self):
        self.requests: list[tuple[str, object]] = []

    async def synthesize(self, text: str, profile: object) -> bytes:
        self.requests.append((text, profile))
        return f"pcm:{text}".encode()


class TestSynthesizeCalibrationAudio:
    async def test_duck_typed_adapter(self):
        adapter = _FakeTts()
        corrupted, manifest = corrupt_entity("QF7HK2", 1)
        samples = [
            ("clean-1", "Your code is QF7HK2.", None),
            ("corrupt-1", f"Your code is {corrupted}.", manifest),
        ]
        out = await synthesize_calibration_audio(adapter, samples, profile="default_female")
        assert [s.sample_id for s in out] == ["clean-1", "corrupt-1"]
        assert out[0].manifest is None and out[1].manifest is manifest
        assert out[0].audio == b"pcm:Your code is QF7HK2."
        assert out[1].mime_type == "audio/pcm;rate=16000"
        assert adapter.requests[0] == ("Your code is QF7HK2.", "default_female")
