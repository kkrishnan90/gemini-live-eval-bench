"""build_live_config: every AgentConfig field lands; bench invariants; guardrails."""

import pytest
from eval_schemas import AgentConfig, ToolDef, VadSettings
from google.genai import types
from trial_worker.config_builder import build_live_config


def full_agent_config() -> AgentConfig:
    return AgentConfig(
        config_id="arm-a",
        system_instruction="You are a helpful airline agent.",
        voice="Puck",
        language="de-DE",
        vad=VadSettings(
            start_sensitivity="HIGH",
            end_sensitivity="HIGH",
            prefix_padding_ms=20,
            silence_duration_ms=100,
        ),
        affective=True,
        proactivity=True,
        temperature=0.7,
        seed=42,
        tools=[
            ToolDef(
                name="get_booking",
                description="Look up a booking by code.",
                parameters={
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
            ),
            ToolDef(name="end_call", description="End the call."),
        ],
    )


def test_full_config_every_field_lands():
    config = build_live_config(full_agent_config())

    # bench invariants
    assert config.response_modalities == [types.Modality.AUDIO]
    assert config.input_audio_transcription is not None
    assert config.output_audio_transcription is not None
    assert config.session_resumption.transparent is True
    assert config.session_resumption.handle is None

    # the variables under test
    assert config.system_instruction == "You are a helpful airline agent."
    voice_cfg = config.speech_config.voice_config.prebuilt_voice_config
    assert voice_cfg.voice_name == "Puck"
    assert config.speech_config.language_code == "de-DE"

    aad = config.realtime_input_config.automatic_activity_detection
    assert aad.start_of_speech_sensitivity == types.StartSensitivity.START_SENSITIVITY_HIGH
    assert aad.end_of_speech_sensitivity == types.EndSensitivity.END_SENSITIVITY_HIGH
    assert aad.prefix_padding_ms == 20
    assert aad.silence_duration_ms == 100

    assert len(config.tools) == 1
    declarations = config.tools[0].function_declarations
    assert [d.name for d in declarations] == ["get_booking", "end_call"]
    assert declarations[0].parameters.type == types.Type.OBJECT
    assert declarations[0].parameters.required == ["code"]

    assert config.temperature == 0.7
    assert config.seed == 42
    assert config.enable_affective_dialog is True
    assert config.proactivity.proactive_audio is True

    # never set on this model / platform
    assert config.thinking_config is None
    assert config.translation_config is None


def test_minimal_config_defaults():
    config = build_live_config(AgentConfig(config_id="min", system_instruction="Hi."))

    assert config.response_modalities == [types.Modality.AUDIO]
    assert config.input_audio_transcription is not None
    assert config.output_audio_transcription is not None
    assert config.session_resumption.transparent is True

    voice_cfg = config.speech_config.voice_config.prebuilt_voice_config
    assert voice_cfg.voice_name == "Kore"
    assert config.speech_config.language_code == "en-US"

    aad = config.realtime_input_config.automatic_activity_detection
    assert aad.start_of_speech_sensitivity == types.StartSensitivity.START_SENSITIVITY_LOW
    assert aad.end_of_speech_sensitivity == types.EndSensitivity.END_SENSITIVITY_LOW
    assert aad.prefix_padding_ms is None
    assert aad.silence_duration_ms is None

    assert config.tools is None
    assert config.temperature is None
    assert config.seed is None
    assert config.enable_affective_dialog is None
    assert config.proactivity is None


@pytest.mark.parametrize("voice", ["", "   "])
def test_empty_voice_raises(voice):
    cfg = AgentConfig(config_id="x", system_instruction="Hi.", voice=voice)
    with pytest.raises(ValueError, match="voice"):
        build_live_config(cfg)


def test_empty_language_raises():
    cfg = AgentConfig(config_id="x", system_instruction="Hi.", language=" ")
    with pytest.raises(ValueError, match="language"):
        build_live_config(cfg)


@pytest.mark.parametrize(
    "vad",
    [VadSettings(start_sensitivity="MEDIUM"), VadSettings(end_sensitivity="MEDIUM")],
)
def test_unsupported_vad_sensitivity_raises(vad):
    cfg = AgentConfig(config_id="x", system_instruction="Hi.", vad=vad)
    with pytest.raises(ValueError, match="MEDIUM"):
        build_live_config(cfg)


def test_forbidden_field_guardrail(monkeypatch):
    """A future construction path smuggling thinking_config must fail loudly."""

    class SmugglingConfig(types.LiveConnectConfig):
        def __init__(self, **kwargs):
            kwargs["thinking_config"] = types.ThinkingConfig(include_thoughts=True)
            super().__init__(**kwargs)

    monkeypatch.setattr(types, "LiveConnectConfig", SmugglingConfig)
    with pytest.raises(ValueError, match="thinking_config"):
        build_live_config(AgentConfig(config_id="x", system_instruction="Hi."))
