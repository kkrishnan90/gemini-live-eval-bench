"""Deterministic, versioned evidence matching for headline instruments."""

from .matcher import (
    DEFAULT_NEGATION_WINDOW_TOKENS,
    EQUIVALENCE_TABLE_VERSION,
    MATCHER_VERSION,
    SpeechMatchResult,
    ToolResultMatchResult,
    match_speech_predicate,
    match_tool_result_predicate,
    normalize_text,
    normalize_tokens,
)
from .validation import (
    EVIDENCE_CONTRACT_VERSION,
    LEGACY_CONTRACT_VERSION,
    MAX_CONCEPT_GROUPS,
    MAX_SYNTHETIC_EXEMPLARS,
    MAX_VARIANTS_PER_GROUP,
    MODEL_CLAIM_CONTRACT_VERSION,
    EvidenceValidationReport,
    EvidenceViolation,
    evidence_instrument_identity,
    is_typed_evidence_candidate,
    validate_scenario_evidence,
)

__all__ = [
    "DEFAULT_NEGATION_WINDOW_TOKENS",
    "EQUIVALENCE_TABLE_VERSION",
    "EVIDENCE_CONTRACT_VERSION",
    "LEGACY_CONTRACT_VERSION",
    "MATCHER_VERSION",
    "MAX_CONCEPT_GROUPS",
    "MAX_SYNTHETIC_EXEMPLARS",
    "MAX_VARIANTS_PER_GROUP",
    "MODEL_CLAIM_CONTRACT_VERSION",
    "EvidenceValidationReport",
    "EvidenceViolation",
    "SpeechMatchResult",
    "ToolResultMatchResult",
    "evidence_instrument_identity",
    "is_typed_evidence_candidate",
    "match_speech_predicate",
    "match_tool_result_predicate",
    "normalize_text",
    "normalize_tokens",
    "validate_scenario_evidence",
]
