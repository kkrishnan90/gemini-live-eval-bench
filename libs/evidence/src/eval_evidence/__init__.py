"""Deterministic, versioned evidence matching for headline instruments."""

from .matcher import (
    DEFAULT_NEGATION_WINDOW_TOKENS,
    EQUIVALENCE_TABLE_VERSION,
    MATCHER_VERSION,
    SpeechMatchResult,
    match_speech_predicate,
    normalize_text,
    normalize_tokens,
)
from .validation import (
    EVIDENCE_CONTRACT_VERSION,
    LEGACY_CONTRACT_VERSION,
    MODEL_CLAIM_CONTRACT_VERSION,
    EvidenceValidationReport,
    EvidenceViolation,
    validate_scenario_evidence,
)

__all__ = [
    "DEFAULT_NEGATION_WINDOW_TOKENS",
    "EQUIVALENCE_TABLE_VERSION",
    "EVIDENCE_CONTRACT_VERSION",
    "LEGACY_CONTRACT_VERSION",
    "MATCHER_VERSION",
    "MODEL_CLAIM_CONTRACT_VERSION",
    "EvidenceValidationReport",
    "EvidenceViolation",
    "SpeechMatchResult",
    "match_speech_predicate",
    "normalize_text",
    "normalize_tokens",
    "validate_scenario_evidence",
]
