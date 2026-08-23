"""Scenario artifacts (reference doc Appendix B, §6)."""

from typing import Any, Literal

from pydantic import Field, model_validator

from ._base import StrictModel

IntentType = Literal["single", "multi", "adversarial"]
ReviewStatus = Literal["pending", "approved", "rejected", "needs_edit"]
EvidenceKind = Literal["legacy_unclassified", "speech_prompt", "tool_fulfillment"]
ToolAttemptOutcome = Literal["any", "success", "error"]


class EntitySpec(StrictModel):
    """A concrete entity instance the caller must convey (e.g. a confirmation code)."""

    type: str
    value: str
    spoken_style: str | None = None  # e.g. "character-by-character"


class Persona(StrictModel):
    """User persona: drives the simulator brain prompt and TTS style prompt."""

    persona_id: str
    name: str | None = None
    description: str | None = None
    speaking_style: str | None = None
    patience: Literal["patient", "impatient"] | None = None
    verbosity: Literal["terse", "chatty"] | None = None
    tech_savviness: Literal["tech-savvy", "confused"] | None = None
    formality: Literal["formal", "casual"] | None = None
    tts_style_prompt: str | None = None


class ToolResultPredicate(StrictModel):
    """Harness-verifiable evidence required before a caller action is released.

    ``result_path`` is a dot-separated path within a successful tool response.
    When omitted, any response without an ``error`` object satisfies the
    predicate.  These predicates are evaluated by the harness from the actual
    model-under-test tool exchange; they are never delegated to the caller LLM.
    """

    expectation_id: str | None = None
    tool_name: str
    result_path: str | None = None
    expected_value: Any = True


class AgentTextPredicate(StrictModel):
    """One of these phrases must occur in the latest evaluated-agent turn."""

    any_of: list[str]


class SpeechConceptVariant(StrictModel):
    """One bounded, auditable wording variant for a required concept."""

    variant_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class SpeechConceptGroup(StrictModel):
    """One required concept, expressed by any one of its bounded variants."""

    concept_id: str = Field(min_length=1)
    variants: list[SpeechConceptVariant] = Field(min_length=1)


class AgentSpeechPredicate(StrictModel):
    """Deterministic speech-act evidence for an uninterrupted agent turn.

    Required concept groups are ANDed; variants within a group are ORed. The
    shared evidence matcher, rather than schema code, owns normalization and
    polarity evaluation.
    """

    predicate_id: str = Field(min_length=1)
    required_concepts: list[SpeechConceptGroup] = Field(min_length=1)
    forbidden_cues: list[str] = Field(default_factory=list)
    negation_cues: list[str] = Field(default_factory=list)
    negation_window_tokens: int = Field(default=3, ge=0, le=12)


class ToolAttemptPredicate(StrictModel):
    """Attempt-count or outcome evidence bound to an expected tool call."""

    expectation_id: str = Field(min_length=1)
    outcome: ToolAttemptOutcome = "any"
    min_attempts: int = Field(default=1, ge=1)
    max_attempts: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_attempt_range(self) -> "ToolAttemptPredicate":
        if self.max_attempts is not None and self.max_attempts < self.min_attempts:
            raise ValueError("max_attempts must be greater than or equal to min_attempts")
        return self


class DecisionNode(StrictModel):
    """One node of the scenario decision tree.

    Resolves a choice the simulated user might face so repeated trials are
    comparable ("accept the earlier flight if the fare increase is under $200,
    otherwise decline").
    """

    node_id: str
    condition: str
    action: str
    evidence_kind: EvidenceKind = "legacy_unclassified"
    required_tool_results: list[ToolResultPredicate] = Field(default_factory=list)
    required_tool_attempts: list[ToolAttemptPredicate] = Field(default_factory=list)
    required_agent_speech: list[AgentSpeechPredicate] = Field(default_factory=list)
    required_agent_text: list[AgentTextPredicate] = Field(default_factory=list)
    children: list["DecisionNode"] = Field(default_factory=list)


class ExpectedToolCall(StrictModel):
    """One entry of the expected tool-call set (ground truth)."""

    expectation_id: str | None = None
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    order: int | None = None  # optional position constraint
    required: bool = True


class StressTestResult(StrictModel):
    """Frontier text-only stress-test outcome (§6 pipeline stage)."""

    model: str
    passed: bool
    transcript_uri: str | None = None
    notes: str | None = None


class ScenarioReview(StrictModel):
    """Human/automated review state, including the stress-test result."""

    status: ReviewStatus = "pending"
    reviewer: str | None = None
    reviewed_at: str | None = None
    stress_test: StressTestResult | None = None
    comments: str | None = None


class Scenario(StrictModel):
    """A single evaluation scenario (Appendix B ``Scenario``)."""

    scenario_id: str
    domain: str
    intent_type: IntentType
    user_goal: str
    decision_tree: list[DecisionNode] = Field(default_factory=list)
    persona_id: str
    entities: list[EntitySpec] = Field(default_factory=list)
    initial_db: dict[str, Any] = Field(default_factory=dict)
    ground_truth_db: dict[str, Any] = Field(default_factory=dict)
    expected_tool_calls: list[ExpectedToolCall] = Field(default_factory=list)
    auth_requirements: dict[str, Any] = Field(default_factory=dict)
    review: ScenarioReview = Field(default_factory=ScenarioReview)
