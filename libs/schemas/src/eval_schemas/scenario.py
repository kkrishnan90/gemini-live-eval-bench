"""Scenario artifacts (reference doc Appendix B, §6)."""

from typing import Any, Literal

from pydantic import Field

from ._base import StrictModel

IntentType = Literal["single", "multi", "adversarial"]
ReviewStatus = Literal["pending", "approved", "rejected", "needs_edit"]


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

    tool_name: str
    result_path: str | None = None
    expected_value: Any = True


class AgentTextPredicate(StrictModel):
    """One of these phrases must occur in the latest evaluated-agent turn."""

    any_of: list[str]


class DecisionNode(StrictModel):
    """One node of the scenario decision tree.

    Resolves a choice the simulated user might face so repeated trials are
    comparable ("accept the earlier flight if the fare increase is under $200,
    otherwise decline").
    """

    node_id: str
    condition: str
    action: str
    required_tool_results: list[ToolResultPredicate] = Field(default_factory=list)
    required_agent_text: list[AgentTextPredicate] = Field(default_factory=list)
    children: list["DecisionNode"] = Field(default_factory=list)


class ExpectedToolCall(StrictModel):
    """One entry of the expected tool-call set (ground truth)."""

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
