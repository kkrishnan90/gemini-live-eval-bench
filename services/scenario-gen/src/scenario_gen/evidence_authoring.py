"""Structured-output schema fragments and coercion for condition evidence."""

from __future__ import annotations

from typing import Any

from eval_schemas import (
    AgentSpeechPredicate,
    DecisionNode,
    ExpectedToolCall,
    SpeechConceptGroup,
    SpeechConceptVariant,
    ToolAttemptPredicate,
    ToolResultPredicate,
)
from pydantic import ValidationError

from .llm import GenerationError, parse_json_field, parse_json_value_field

SPEECH_PREDICATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "predicate_id": {"type": "string"},
        "required_concepts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "concept_id": {"type": "string"},
                    "variants": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "variant_id": {"type": "string"},
                                "text": {"type": "string"},
                            },
                            "required": ["variant_id", "text"],
                        },
                    },
                },
                "required": ["concept_id", "variants"],
            },
        },
        "forbidden_cues": {"type": "array", "items": {"type": "string"}},
        "negation_cues": {"type": "array", "items": {"type": "string"}},
        "negation_window_tokens": {"type": "integer"},
    },
    "required": [
        "predicate_id",
        "required_concepts",
        "forbidden_cues",
        "negation_cues",
        "negation_window_tokens",
    ],
}

TOOL_RESULT_PREDICATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "expectation_id": {"type": "string"},
        "tool_name": {"type": "string"},
        "result_path": {"type": "string"},
        "expected_value_json": {
            "type": "string",
            "description": "Exact expected JSON scalar/object/array encoded as a JSON string.",
        },
    },
    "required": ["expectation_id", "tool_name", "result_path", "expected_value_json"],
}

TOOL_ATTEMPT_PREDICATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "expectation_id": {"type": "string"},
        "outcome": {"type": "string", "enum": ["any", "success", "error"]},
        "min_attempts": {"type": "integer"},
        "max_attempts": {
            "type": "integer",
            "description": "Maximum attempts, or 0 when no maximum is declared.",
        },
    },
    "required": ["expectation_id", "outcome", "min_attempts", "max_attempts"],
}

DECISION_NODE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "node_id": {"type": "string"},
        "condition": {"type": "string"},
        "action": {"type": "string"},
        "evidence_kind": {
            "type": "string",
            "enum": ["speech_prompt", "tool_fulfillment"],
        },
        "required_agent_speech": {"type": "array", "items": SPEECH_PREDICATE_SCHEMA},
        "required_tool_results": {
            "type": "array",
            "items": TOOL_RESULT_PREDICATE_SCHEMA,
        },
        "required_tool_attempts": {
            "type": "array",
            "items": TOOL_ATTEMPT_PREDICATE_SCHEMA,
        },
    },
    "required": [
        "node_id",
        "condition",
        "action",
        "evidence_kind",
        "required_agent_speech",
        "required_tool_results",
        "required_tool_attempts",
    ],
}

EXPECTED_TOOL_CALL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "expectation_id": {"type": "string"},
        "name": {"type": "string"},
        "args_json": {"type": "string", "description": "JSON object string."},
        "order": {"type": "integer"},
        "required": {"type": "boolean"},
    },
    "required": ["expectation_id", "name", "args_json", "order", "required"],
}

OPTIONAL_EXPECTED_TOOL_CALL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "expectation_id": {"type": "string"},
        "name": {"type": "string"},
        "args_json": {"type": "string", "description": "JSON object string."},
        "order": {"type": "integer"},
    },
    "required": ["expectation_id", "name", "args_json", "order"],
}


def _coerce_decision_node(raw: dict[str, Any], fallback_id: str) -> DecisionNode:

    speech_predicates = []
    for raw_predicate in raw.get("required_agent_speech", []):
        groups = [
            SpeechConceptGroup(
                concept_id=str(group.get("concept_id", "")),
                variants=[
                    SpeechConceptVariant(
                        variant_id=str(variant.get("variant_id", "")),
                        text=str(variant.get("text", "")),
                    )
                    for variant in group.get("variants", [])
                ],
            )
            for group in raw_predicate.get("required_concepts", [])
        ]
        speech_predicates.append(
            AgentSpeechPredicate(
                predicate_id=str(raw_predicate.get("predicate_id", "")),
                required_concepts=groups,
                forbidden_cues=[str(cue) for cue in raw_predicate.get("forbidden_cues", [])],
                negation_cues=[str(cue) for cue in raw_predicate.get("negation_cues", [])],
                negation_window_tokens=int(raw_predicate.get("negation_window_tokens", 3)),
            )
        )

    result_predicates = [
        ToolResultPredicate(
            expectation_id=str(predicate.get("expectation_id", "")),
            tool_name=str(predicate.get("tool_name", "")),
            result_path=str(predicate.get("result_path", "")),
            expected_value=parse_json_value_field(
                str(predicate.get("expected_value_json", "null")),
                "expected_value_json",
            ),
        )
        for predicate in raw.get("required_tool_results", [])
    ]
    attempt_predicates = []
    for predicate in raw.get("required_tool_attempts", []):
        max_attempts = int(predicate.get("max_attempts", 0))
        attempt_predicates.append(
            ToolAttemptPredicate(
                expectation_id=str(predicate.get("expectation_id", "")),
                outcome=str(predicate.get("outcome", "any")),
                min_attempts=int(predicate.get("min_attempts", 1)),
                max_attempts=max_attempts if max_attempts != 0 else None,
            )
        )

    return DecisionNode(
        node_id=str(raw.get("node_id", fallback_id)),
        condition=str(raw.get("condition", "")),
        action=str(raw.get("action", "")),
        evidence_kind=str(raw.get("evidence_kind", "legacy_unclassified")),
        required_agent_speech=speech_predicates,
        required_tool_results=result_predicates,
        required_tool_attempts=attempt_predicates,
    )


def coerce_decision_node(raw: dict[str, Any], fallback_id: str) -> DecisionNode:
    """Coerce one model-authored node without deriving evidence from caller action."""

    try:
        return _coerce_decision_node(raw, fallback_id)
    except (TypeError, ValueError, ValidationError) as exc:
        raise GenerationError(f"invalid typed condition evidence: {exc}") from exc


def _coerce_expected_tool_call(
    raw: dict[str, Any],
    fallback_order: int,
    *,
    force_required: bool | None = None,
) -> ExpectedToolCall:

    required = bool(raw.get("required", True)) if force_required is None else force_required
    return ExpectedToolCall(
        expectation_id=str(raw.get("expectation_id", "")),
        name=str(raw.get("name", "")),
        arguments=parse_json_field(raw.get("args_json", "{}"), "args_json"),
        order=int(raw.get("order", fallback_order)),
        required=required,
    )


def coerce_expected_tool_call(
    raw: dict[str, Any],
    fallback_order: int,
    *,
    force_required: bool | None = None,
) -> ExpectedToolCall:
    """Coerce one expected call with stable identity and exact arguments."""

    try:
        return _coerce_expected_tool_call(
            raw,
            fallback_order,
            force_required=force_required,
        )
    except (TypeError, ValueError, ValidationError) as exc:
        raise GenerationError(f"invalid expected tool call: {exc}") from exc
