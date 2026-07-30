"""WER (5.5): known pairs, normalization, transcript divergence. No GCP calls."""

import math

from eval_metrics import normalize_words, transcript_divergence, wer


def test_identical_is_zero():
    assert wer("the quick brown fox jumps", "the quick brown fox jumps") == 0.0


def test_one_substitution_in_five_words_is_point_two():
    assert wer("the quick brown fox jumps", "the quick brown fox leaps") == 0.2


def test_case_and_punctuation_insensitive():
    assert wer("Hello, world! How are you?", "hello world how are you") == 0.0
    assert wer("I've verified your identity.", "i've verified your identity") == 0.0


def test_insertion_and_deletion():
    assert wer("a b c d", "a b c d e") == 0.25  # one insertion over 4 ref words
    assert wer("a b c d", "a b c") == 0.25  # one deletion


def test_empty_reference_conventions():
    assert wer("", "") == 0.0
    assert wer("...", "!!") == 0.0  # punctuation-only normalizes to empty
    assert wer("", "hello") == math.inf


def test_normalize_words():
    assert normalize_words("  Hello,   WORLD!  ") == ["hello", "world"]
    assert normalize_words("Q-F-7-H-K-2.") == ["q", "f", "7", "h", "k", "2"]
    assert normalize_words("I've") == ["i've"]


def test_transcript_divergence_flags_divergent_turns(synthetic_trace):
    # Agent turns with text: turn 0 "Hello, how can I help you today?" (7 words),
    # turn 1 "I found your booking." (4 words).
    refs = [
        "hello how can I help you today",  # identical after normalization -> 0.0
        "I found the box",  # 2 subs over 4 ref words -> 0.5 -> flagged
    ]
    result = transcript_divergence(synthetic_trace, refs)
    per_turn = {row["index"]: row["wer"] for row in result["per_turn"]}
    assert per_turn[0] == 0.0
    assert per_turn[1] == 0.5
    assert result["flagged_turns"] == [1]
    # Pooled: 2 edits over 11 reference words.
    assert math.isclose(result["wer"], 2 / 11)
    assert result["unpaired_reference"] == 0
    assert result["unpaired_agent_turns"] == 0


def test_transcript_divergence_counts_unpaired(synthetic_trace):
    result = transcript_divergence(synthetic_trace, ["hello how can I help you today"])
    assert result["unpaired_agent_turns"] == 1
    assert result["flagged_turns"] == []


def test_transcript_divergence_empty_reference(synthetic_trace):
    result = transcript_divergence(synthetic_trace, [])
    assert result["wer"] is None
    assert result["flagged_turns"] == []
