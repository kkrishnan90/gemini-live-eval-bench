"""Versioned caller-simulator configuration snapshotted into every run."""

from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from ._base import StrictModel

SIMULATOR_LIVE_MODEL = "gemini-live-2.5-flash-native-audio"

SimulatorBackend = Literal["gemini_tts", "gemini_live_native"]
SimulatorInteractionMode = Literal["controlled", "naturalistic"]
SimulatorVadMode = Literal["explicit", "automatic"]
ConditionEvidenceMode = Literal[
    "legacy_unclassified", "harness_evidence", "model_claim_experimental"
]

# The 30 prebuilt voices documented for Gemini Live on Vertex AI. Keep this
# closed so a run cannot silently depend on an unqualified or misspelled voice.
LiveVoiceName = Literal[
    "Zephyr",
    "Kore",
    "Orus",
    "Autonoe",
    "Umbriel",
    "Erinome",
    "Laomedeia",
    "Schedar",
    "Achird",
    "Sadachbia",
    "Puck",
    "Fenrir",
    "Aoede",
    "Enceladus",
    "Algieba",
    "Algenib",
    "Achernar",
    "Gacrux",
    "Zubenelgenubi",
    "Sadaltager",
    "Charon",
    "Leda",
    "Callirrhoe",
    "Iapetus",
    "Despina",
    "Rasalgethi",
    "Alnilam",
    "Pulcherrima",
    "Vindemiatrix",
    "Sulafat",
]


class SimulatorFeatureFlags(StrictModel):
    """Rollout gates captured with the run instead of read from mutable env."""

    live_native_enabled: bool = False
    affective_dialog_enabled: bool = False
    proactive_audio_enabled: bool = False
    transactional_prefetch_enabled: bool = False

    model_config = ConfigDict(extra="forbid", frozen=True)


class SimulatorConfig(StrictModel):
    """Immutable, fully resolved caller-simulator instrument configuration.

    ``gemini_tts`` remains the backwards-compatible control. Live-native is an
    explicitly enabled experimental instrument until it passes the release
    qualification gates; it never changes the evaluated-agent model.
    """

    backend: SimulatorBackend = "gemini_tts"
    model: Literal["gemini-live-2.5-flash-native-audio"] = SIMULATOR_LIVE_MODEL
    support_tier: Literal["official"] = "official"
    voice: LiveVoiceName = "Kore"
    language_code: str = Field(default="en-US", min_length=2)
    interaction_mode: SimulatorInteractionMode = "controlled"
    vad_mode: SimulatorVadMode = "explicit"
    state_driver: Literal["function_tool", "harness_context"] = "function_tool"
    condition_evidence_mode: ConditionEvidenceMode = "legacy_unclassified"
    evidence_contract_version: str = Field(default="legacy-v1", min_length=1)
    affective_dialog: bool = False
    proactive_audio: bool = False
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    seed: int | None = None
    simulator_release: str = Field(default="legacy-tts-v1", min_length=1)
    feature_flags: SimulatorFeatureFlags = Field(default_factory=SimulatorFeatureFlags)

    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="after")
    def validate_backend_capabilities(self) -> "SimulatorConfig":
        flags = self.feature_flags
        if self.backend == "gemini_tts":
            if self.simulator_release != "legacy-tts-v1":
                raise ValueError("gemini_tts requires simulator_release='legacy-tts-v1'")
            if self.interaction_mode != "controlled" or self.vad_mode != "explicit":
                raise ValueError(
                    "gemini_tts supports only controlled interaction with explicit VAD"
                )
            if self.affective_dialog or self.proactive_audio:
                raise ValueError("affective/proactive audio require the Live-native simulator")
        else:
            if not self.simulator_release.startswith("vertex-live-native-v"):
                raise ValueError(
                    "gemini_live_native requires a vertex-live-native-v* simulator release"
                )
            if not flags.live_native_enabled:
                raise ValueError(
                    "gemini_live_native requires feature_flags.live_native_enabled=true"
                )
            expected_vad = "explicit" if self.interaction_mode == "controlled" else "automatic"
            if self.vad_mode != expected_vad:
                raise ValueError(
                    f"{self.interaction_mode} interaction requires vad_mode={expected_vad!r}"
                )

        if self.affective_dialog:
            if self.interaction_mode != "naturalistic" or not flags.affective_dialog_enabled:
                raise ValueError(
                    "affective_dialog requires naturalistic mode and its experimental feature flag"
                )
        if self.proactive_audio:
            if self.interaction_mode != "naturalistic" or not flags.proactive_audio_enabled:
                raise ValueError(
                    "proactive_audio requires naturalistic mode and its experimental feature flag"
                )
        return self
