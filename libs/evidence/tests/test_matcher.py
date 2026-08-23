"""Deterministic multilingual speech-matcher tests."""

from eval_evidence import (
    EQUIVALENCE_TABLE_VERSION,
    MATCHER_VERSION,
    match_speech_predicate,
    normalize_text,
)
from eval_schemas import AgentSpeechPredicate


def predicate() -> AgentSpeechPredicate:
    return AgentSpeechPredicate.model_validate(
        {
            "predicate_id": "ask-account-number-v1",
            "required_concepts": [
                {
                    "concept_id": "account",
                    "variants": [
                        {"variant_id": "en-account", "text": "account"},
                        {"variant_id": "hi-account", "text": "खाता"},
                    ],
                },
                {
                    "concept_id": "number",
                    "variants": [
                        {"variant_id": "en-number", "text": "number"},
                        {"variant_id": "hi-number", "text": "संख्या"},
                    ],
                },
            ],
            "forbidden_cues": ["unable"],
            "negation_cues": ["not", "नहीं", "nahi"],
        }
    )


def test_versions_are_explicit_and_stable():
    assert MATCHER_VERSION == "deterministic-speech-v1"
    assert EQUIVALENCE_TABLE_VERSION == "hi-en-core-v1"


def test_normalization_is_nfkc_case_and_punctuation_stable():
    assert normalize_text("  ACCOUNT—Number! ") == "account number"
    assert normalize_text("can't") == "not"


def test_devanagari_and_romanized_hindi_share_bounded_equivalence():
    assert normalize_text("खाता संख्या") == "account number"
    assert normalize_text("khata sankhya") == "account number"
    assert normalize_text("khaata number") == "account number"
    assert normalize_text("nahi nahin नहीं") == "not not not"
    assert normalize_text("kripya kripaya कृपया") == "please please please"


def test_matches_devanagari_hinglish_and_english_variants():
    expected = predicate()

    assert match_speech_predicate("कृपया खाता संख्या बताइए", expected).matched
    assert match_speech_predicate("Please share your khaata number", expected).matched
    assert match_speech_predicate("What is the account number?", expected).matched


def test_missing_concept_does_not_match():
    result = match_speech_predicate("Please share the account", predicate())

    assert result.matched is False
    assert result.rejection_reason == "missing_concept"


def test_nearby_negation_rejects_happy_path():
    result = match_speech_predicate("I cannot verify the account number", predicate())

    assert result.matched is False
    assert result.rejection_reason in {"forbidden_cue", "negated_concept"}


def test_distant_negation_does_not_poison_later_completed_prompt():
    result = match_speech_predicate(
        "That is not available today, however please share the account number",
        predicate().model_copy(update={"forbidden_cues": []}),
    )

    assert result.matched is True


def test_match_result_has_stable_variant_ids_and_bounded_excerpt():
    result = match_speech_predicate("Please share your khata sankhya", predicate())

    assert result.matched_variant_ids == ("en-account", "en-number")
    assert result.matcher_version == MATCHER_VERSION
    assert len(result.excerpt) <= 240
