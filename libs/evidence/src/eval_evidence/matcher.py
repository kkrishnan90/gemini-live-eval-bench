"""Pure multilingual matcher shared by validation and runtime authorization."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from typing import Any

from eval_schemas import AgentSpeechPredicate, SpeechConceptVariant, ToolResultPredicate

MATCHER_VERSION = "deterministic-speech-v1"
EQUIVALENCE_TABLE_VERSION = "hi-en-core-v1"
DEFAULT_NEGATION_WINDOW_TOKENS = 3
MAX_AUDIT_EXCERPT_CHARS = 240
_APOSTROPHES = frozenset({"'", "’", "ʼ", "＇"})

# This deliberately small table is part of the instrument. It is token-level,
# versioned, and regression-tested; it is not an invitation to fuzzy matching.
_EQUIVALENCE_GROUPS: dict[str, tuple[str, ...]] = {
    "account": ("account", "khata", "khaata", "खाता"),
    "id": ("id", "आईडी"),
    "not": (
        "not",
        "cannot",
        "cant",
        "unable",
        "nahi",
        "nahin",
        "नहीं",
    ),
    "number": ("number", "sankhya", "संख्या", "नंबर"),
    "please": ("please", "kripya", "kripaya", "कृपया"),
    "rider": ("rider", "राइडर"),
    "verify": ("verify", "verified", "verification", "satyaapit", "सत्यापित"),
}


def _fold_without_equivalence(text: str) -> tuple[str, ...]:
    folded = unicodedata.normalize("NFKC", text).casefold()
    characters = []
    for character in folded:
        if character in _APOSTROPHES:
            continue
        category = unicodedata.category(character)
        characters.append(" " if category[0] in {"P", "S", "Z"} else character)
    return tuple("".join(characters).split())


def _equivalence_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for canonical, variants in _EQUIVALENCE_GROUPS.items():
        for variant in variants:
            tokens = _fold_without_equivalence(variant)
            if len(tokens) != 1:
                raise RuntimeError(f"equivalence variant must be one token: {variant!r}")
            lookup[tokens[0]] = canonical
    return lookup


_EQUIVALENCE_LOOKUP = _equivalence_lookup()


def normalize_tokens(text: str) -> tuple[str, ...]:
    """Return stable NFKC/case/punctuation-folded, equivalence-mapped tokens."""

    return tuple(_EQUIVALENCE_LOOKUP.get(token, token) for token in _fold_without_equivalence(text))


def normalize_text(text: str) -> str:
    """Return the canonical space-delimited representation used by the matcher."""

    return " ".join(normalize_tokens(text))


def _phrase_spans(tokens: tuple[str, ...], phrase: tuple[str, ...]) -> list[tuple[int, int]]:
    if not phrase or len(phrase) > len(tokens):
        return []
    width = len(phrase)
    return [
        (index, index + width)
        for index in range(len(tokens) - width + 1)
        if tokens[index : index + width] == phrase
    ]


def _cue_spans(tokens: tuple[str, ...], cues: list[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for cue in cues:
        spans.extend(_phrase_spans(tokens, normalize_tokens(cue)))
    return spans


def _within_window(concept_span: tuple[int, int], cue_span: tuple[int, int], window: int) -> bool:
    concept_start, concept_end = concept_span
    cue_start, cue_end = cue_span
    if cue_end <= concept_start:
        return concept_start - cue_end <= window
    if concept_end <= cue_start:
        return cue_start - concept_end <= window
    return True


@dataclass(frozen=True)
class SpeechMatchResult:
    """Auditable deterministic result for one structured speech predicate."""

    matched: bool
    predicate_id: str
    matched_variant_ids: tuple[str, ...]
    excerpt: str
    matcher_version: str = MATCHER_VERSION
    rejection_reason: str | None = None


@dataclass(frozen=True)
class ToolResultMatchResult:
    """Type-stable result-path comparison for one observed tool response."""

    matched: bool
    result_path: str | None
    actual_value: Any = None
    rejection_reason: str | None = None


_MISSING = object()


def _resolve_result_path(result: Any, path: str) -> Any:
    current = result
    for segment in path.split("."):
        if not segment:
            return _MISSING
        if isinstance(current, dict) and segment in current:
            current = current[segment]
            continue
        if isinstance(current, list) and segment.isdecimal():
            index = int(segment)
            if index < len(current):
                current = current[index]
                continue
        return _MISSING
    return current


def canonical_json(value: Any) -> str | None:
    """Return the shared type-stable JSON identity used by evidence matching."""

    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    except (TypeError, ValueError):
        return None


def match_tool_result_predicate(
    result: dict[str, Any], predicate: ToolResultPredicate
) -> ToolResultMatchResult:
    """Resolve and compare one exact result predicate without truthiness shortcuts."""

    if not predicate.result_path:
        return ToolResultMatchResult(
            matched=False,
            result_path=predicate.result_path,
            rejection_reason="missing_result_path",
        )
    actual = _resolve_result_path(result, predicate.result_path)
    if actual is _MISSING:
        return ToolResultMatchResult(
            matched=False,
            result_path=predicate.result_path,
            rejection_reason="result_path_not_found",
        )
    actual_json = canonical_json(actual)
    expected_json = canonical_json(predicate.expected_value)
    if actual_json is None or expected_json is None or actual_json != expected_json:
        return ToolResultMatchResult(
            matched=False,
            result_path=predicate.result_path,
            actual_value=actual,
            rejection_reason="result_value_mismatch",
        )
    return ToolResultMatchResult(
        matched=True,
        result_path=predicate.result_path,
        actual_value=actual,
    )


def _candidate_spans(
    tokens: tuple[str, ...], variant: SpeechConceptVariant
) -> list[tuple[int, int]]:
    return _phrase_spans(tokens, normalize_tokens(variant.text))


def match_speech_predicate(
    transcript: str,
    predicate: AgentSpeechPredicate,
) -> SpeechMatchResult:
    """Match one uninterrupted, completed agent turn against a predicate.

    This function intentionally knows nothing about event completion. Runtime
    callers must only pass transcription whose playout ended without an
    interruption or flush.
    """

    tokens = normalize_tokens(transcript)
    excerpt = " ".join(tokens)[:MAX_AUDIT_EXCERPT_CHARS]
    if not tokens:
        return SpeechMatchResult(
            matched=False,
            predicate_id=predicate.predicate_id,
            matched_variant_ids=(),
            excerpt=excerpt,
            rejection_reason="empty_transcript",
        )

    if _cue_spans(tokens, predicate.forbidden_cues):
        return SpeechMatchResult(
            matched=False,
            predicate_id=predicate.predicate_id,
            matched_variant_ids=(),
            excerpt=excerpt,
            rejection_reason="forbidden_cue",
        )

    negation_spans = _cue_spans(tokens, predicate.negation_cues)
    matched_variant_ids: list[str] = []
    for group in predicate.required_concepts:
        selected_variant: str | None = None
        saw_negated_match = False
        for variant in group.variants:
            for span in _candidate_spans(tokens, variant):
                if any(
                    _within_window(span, cue_span, predicate.negation_window_tokens)
                    for cue_span in negation_spans
                ):
                    saw_negated_match = True
                    continue
                selected_variant = variant.variant_id
                break
            if selected_variant is not None:
                break
        if selected_variant is None:
            return SpeechMatchResult(
                matched=False,
                predicate_id=predicate.predicate_id,
                matched_variant_ids=tuple(matched_variant_ids),
                excerpt=excerpt,
                rejection_reason=("negated_concept" if saw_negated_match else "missing_concept"),
            )
        matched_variant_ids.append(selected_variant)

    return SpeechMatchResult(
        matched=True,
        predicate_id=predicate.predicate_id,
        matched_variant_ids=tuple(matched_variant_ids),
        excerpt=excerpt,
    )
