"""AgentConfig → LiveConnectConfig (spec §7.2 config table; Appendix A shape).

The evaluated "system" is a configuration: everything the bench varies lands
here. Bench invariants that are *always* set regardless of the AgentConfig:

- ``response_modalities=["AUDIO"]`` — the native-audio model is audio-out only;
- both transcriptions on — primary text artifacts for the text judges;
- ``session_resumption`` transparent — a network blip becomes a resumed trial,
  not a discarded one (spec §16 item 8).

Guardrails: ``thinking_config`` is not supported by this model and
``translation_config`` is rejected on Vertex — both are checked defensively on
the produced config so no future field-smuggling path can sneak them through.
"""

from __future__ import annotations

from eval_schemas import AgentConfig, ToolDef
from google.genai import types

#: Default model ID (gemini-live-2.5-flash-native-audio); exported for
#: backward-compatible imports.  New code should read agent_config.model.
DEFAULT_MODEL_ID = "gemini-live-2.5-flash-native-audio"

#: Deprecated alias kept for any callers that imported MODEL_ID directly.
#: Will be removed in a future cleanup; use DEFAULT_MODEL_ID instead.
MODEL_ID = DEFAULT_MODEL_ID

#: The only model for which we hard-assert that thinking/translation are absent.
#: Preview models are passed through unvalidated; the first live trial validates
#: them — the Live API will reject the config if they are unsupported.
_STRICT_GUARDRAIL_MODEL = DEFAULT_MODEL_ID

_FORBIDDEN_FIELDS = ("thinking_config", "translation_config")

_START_SENSITIVITY = {
    "LOW": types.StartSensitivity.START_SENSITIVITY_LOW,
    "HIGH": types.StartSensitivity.START_SENSITIVITY_HIGH,
}
_END_SENSITIVITY = {
    "LOW": types.EndSensitivity.END_SENSITIVITY_LOW,
    "HIGH": types.EndSensitivity.END_SENSITIVITY_HIGH,
}


def _map_sensitivity(value: str, table: dict[str, object], which: str) -> object:
    try:
        return table[value]
    except KeyError:
        msg = (
            f"VAD {which} sensitivity {value!r} is not supported by the Live API "
            f"(google-genai exposes only {sorted(table)})"
        )
        raise ValueError(msg) from None


def _build_tools(tool_defs: list[ToolDef]) -> list[types.Tool] | None:
    """All tools must be declared at session start; none can be added later."""
    if not tool_defs:
        return None
    declarations = [
        types.FunctionDeclaration(
            name=tool.name,
            description=tool.description,
            parameters=tool.parameters or None,
        )
        for tool in tool_defs
    ]
    return [types.Tool(function_declarations=declarations)]


def build_live_config(agent_config: AgentConfig) -> types.LiveConnectConfig:
    """Build the LiveConnectConfig for one agent configuration under test.

    Raises:
        ValueError: empty voice/language, an unsupported VAD sensitivity, or a
            forbidden field (thinking/translation) present on the result.
    """
    voice = agent_config.voice.strip()
    language = agent_config.language.strip()
    if not voice:
        raise ValueError("agent_config.voice must be a non-empty voice name (e.g. 'Kore')")
    if not language:
        raise ValueError("agent_config.language must be a non-empty BCP-47 code (e.g. 'en-US')")

    vad = agent_config.vad
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=agent_config.system_instruction,
        tools=_build_tools(agent_config.tools),
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            ),
            language_code=language,
        ),
        input_audio_transcription={},
        output_audio_transcription={},
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                start_of_speech_sensitivity=_map_sensitivity(
                    vad.start_sensitivity, _START_SENSITIVITY, "start"
                ),
                end_of_speech_sensitivity=_map_sensitivity(
                    vad.end_sensitivity, _END_SENSITIVITY, "end"
                ),
                prefix_padding_ms=vad.prefix_padding_ms,
                silence_duration_ms=vad.silence_duration_ms,
            )
        ),
        session_resumption=types.SessionResumptionConfig(transparent=True),
        temperature=agent_config.temperature,
        seed=agent_config.seed,
        enable_affective_dialog=agent_config.affective or None,
        proactivity=(
            types.ProactivityConfig(proactive_audio=True) if agent_config.proactivity else None
        ),
    )

    # Defensive: no construction path above sets these today, but a future
    # field smuggled through (e.g. a passthrough kwargs dict) must fail loudly.
    # Only hard-assert for the 2.5 native-audio model; preview models are passed
    # through unvalidated — the Live API rejects them on first connect if they
    # turn out to be unsupported (no bench-side false positives for new models).
    model_id = agent_config.model
    if model_id == _STRICT_GUARDRAIL_MODEL:
        for field in _FORBIDDEN_FIELDS:
            if getattr(config, field, None) is not None:
                msg = (
                    f"{field} must never be set: thinking is unsupported by {model_id} "
                    "and translation_config is rejected on Vertex"
                )
                raise ValueError(msg)
    return config
