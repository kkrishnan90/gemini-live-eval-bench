"""Agent configuration and the §4.3 onboarding input contract."""

from typing import Any, Literal

from pydantic import Field, field_validator

from ._base import StrictModel

VadSensitivity = Literal["LOW", "MEDIUM", "HIGH"]

#: The benchmarked model is an invariant, not an A/B arm. The caller simulator
#: has its own separately versioned model configuration.
AgentUnderTestModel = Literal["gemini-live-2.5-flash-native-audio"]
# Backwards-compatible public alias used by existing imports.
LiveModelId = AgentUnderTestModel

#: The default model used when no model is specified (backward-compatible).
DEFAULT_LIVE_MODEL: LiveModelId = "gemini-live-2.5-flash-native-audio"


class VadSettings(StrictModel):
    """Voice-activity-detection settings passed to Live connect."""

    start_sensitivity: VadSensitivity = "LOW"
    end_sensitivity: VadSensitivity = "LOW"
    prefix_padding_ms: int | None = None
    silence_duration_ms: int | None = None


class ToolDef(StrictModel):
    """Function declaration exposed to the Live agent."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)  # JSON schema


class AgentConfig(StrictModel):
    """One agent configuration under test (an A/B arm)."""

    config_id: str
    system_instruction: str
    voice: str = "Kore"
    language: str = "en-US"
    model: LiveModelId = DEFAULT_LIVE_MODEL
    vad: VadSettings = Field(default_factory=VadSettings)
    affective: bool = False
    proactivity: bool = False
    temperature: float | None = None
    seed: int | None = None
    tools: list[ToolDef] = Field(default_factory=list)

    @field_validator("model", mode="before")
    @classmethod
    def normalize_legacy_preview_model(cls, value: object) -> object:
        """Read old stored configs safely while enforcing the fixed benchmark.

        Preview model IDs were previously selectable. Normalizing those two
        known historical values avoids making stored runs unreadable, while any
        unknown model remains a validation error.
        """

        if value in {
            "gemini-3.5-flash-live-preview",
            "gemini-3.5-flash-lite-live-preview",
        }:
            return DEFAULT_LIVE_MODEL
        return value


# --- §4.3 input contract (what the onboarding wizard produces) ---------------


class EntityTypeDef(StrictModel):
    """Entity type declared in the use case (name + pattern + spoken style)."""

    name: str
    pattern: str | None = None
    spoken_style: str | None = None


class UseCaseSpec(StrictModel):
    """The ``use_case`` block of the onboarding contract."""

    name: str
    overview: str
    resolution_definition: str | None = None
    policies: list[str] = Field(default_factory=list)
    entity_types: list[EntityTypeDef] = Field(default_factory=list)


class UseCase(StrictModel):
    """Top-level §4.3 input contract: use case + agent configs."""

    use_case: UseCaseSpec
    agent_configs: list[AgentConfig] = Field(default_factory=list)
