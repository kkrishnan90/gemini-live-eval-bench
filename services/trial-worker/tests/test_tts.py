"""Tests for the simulator TTS adapter layer (Phase 4.2).

Unit tests run against scripted fakes (no network). The real-API fidelity
checks are ``@pytest.mark.integration`` and skip cleanly without
GOOGLE_CLOUD_PROJECT / ADC — same convention as test_smoke_integration.py.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any

import pytest
from audiobus import SAMPLE_RATE_USER, pcm_duration_ms
from eval_schemas import Persona
from trial_worker.tts import (
    Chirp3Adapter,
    GeminiTtsAdapter,
    TtsError,
    VoiceProfile,
    VoiceRegistry,
    make_adapter,
)

# ------------------------------------------------------------------ helpers


def make_sine_pcm(duration_ms: float, sample_rate: int, freq_hz: float = 440.0) -> bytes:
    """16-bit LE mono sine tone."""
    n = int(sample_rate * duration_ms / 1000)
    samples = bytearray()
    for i in range(n):
        value = int(20000 * math.sin(2 * math.pi * freq_hz * i / sample_rate))
        samples += value.to_bytes(2, "little", signed=True)
    return bytes(samples)


GEMINI_PROFILE = VoiceProfile(name="test-gemini", provider="gemini_tts", voice_name="Kore")
STYLED_PROFILE = VoiceProfile(
    name="test-styled",
    provider="gemini_tts",
    voice_name="Aoede",
    style_prompt="Speak English with a strong French accent",
)
CHIRP_PROFILE = VoiceProfile(
    name="test-chirp",
    provider="chirp3_hd",
    voice_name="en-US-Chirp3-HD-Charon",
    speaking_rate=1.2,
)


# ------------------------------------------------- fake google-genai client


@dataclass
class FakeInlineData:
    data: bytes | None = None
    mime_type: str | None = None


@dataclass
class FakePart:
    inline_data: FakeInlineData | None = None


@dataclass
class FakeContent:
    parts: list[FakePart] = field(default_factory=list)


@dataclass
class FakeCandidate:
    content: FakeContent | None = None


@dataclass
class FakeGenerateResponse:
    candidates: list[FakeCandidate] = field(default_factory=list)


def audio_response(pcm: bytes, mime_type: str = "audio/pcm;rate=24000") -> FakeGenerateResponse:
    part = FakePart(inline_data=FakeInlineData(data=pcm, mime_type=mime_type))
    return FakeGenerateResponse(candidates=[FakeCandidate(content=FakeContent(parts=[part]))])


class FakeGenaiClient:
    """Mimics ``client.aio.models.generate_content`` and records the request."""

    def __init__(self, response: FakeGenerateResponse | Exception) -> None:
        self._response = response
        self.requests: list[dict[str, Any]] = []
        self.aio = self
        self.models = self

    async def generate_content(self, **kwargs: Any) -> FakeGenerateResponse:
        self.requests.append(kwargs)
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


# ---------------------------------------------------- GeminiTtsAdapter unit


async def test_gemini_resamples_24k_to_16k_preserving_duration():
    pcm_24k = make_sine_pcm(600, 24_000)
    client = FakeGenaiClient(audio_response(pcm_24k))
    adapter = GeminiTtsAdapter(client)

    out = await adapter.synthesize("Hello there", GEMINI_PROFILE)

    assert pcm_duration_ms(out, SAMPLE_RATE_USER) == pytest.approx(600, abs=1)
    request = client.requests[0]
    assert request["model"] == "gemini-2.5-flash-tts"
    assert request["contents"] == "Hello there"
    speech = request["config"].speech_config
    assert speech.voice_config.prebuilt_voice_config.voice_name == "Kore"
    assert request["config"].response_modalities == ["AUDIO"]


async def test_gemini_prepends_style_prompt_when_set():
    client = FakeGenaiClient(audio_response(make_sine_pcm(100, 24_000)))
    adapter = GeminiTtsAdapter(client)

    await adapter.synthesize("My booking code is X4F9", STYLED_PROFILE)

    contents = client.requests[0]["contents"]
    assert contents.startswith("Speak English with a strong French accent")
    assert contents.endswith("My booking code is X4F9")


async def test_gemini_model_id_ctor_override():
    client = FakeGenaiClient(audio_response(make_sine_pcm(40, 24_000)))
    adapter = GeminiTtsAdapter(client, model_id="gemini-2.5-pro-tts")

    await adapter.synthesize("hi", GEMINI_PROFILE)

    assert client.requests[0]["model"] == "gemini-2.5-pro-tts"


async def test_gemini_empty_response_raises_tts_error():
    client = FakeGenaiClient(FakeGenerateResponse(candidates=[]))
    adapter = GeminiTtsAdapter(client)

    with pytest.raises(TtsError, match="no inline audio"):
        await adapter.synthesize("hi", GEMINI_PROFILE)


async def test_gemini_provider_exception_wrapped_as_tts_error():
    client = FakeGenaiClient(RuntimeError("quota"))
    adapter = GeminiTtsAdapter(client)

    with pytest.raises(TtsError, match="request failed"):
        await adapter.synthesize("hi", GEMINI_PROFILE)


def test_tts_style_config_multi_dimensional_composition():
    from trial_worker.tts.gemini_tts import TtsStyleConfig

    config = TtsStyleConfig(
        role="elderly customer",
        emotion="frustrated",
        pace="slow, deliberate",
        acoustic_environment="noisy airport terminal",
        accent="strong French accent",
    )
    prompt = config.compose_prompt()
    assert "Speak as a frustrated elderly customer" in prompt
    assert "with a slow, deliberate pace" in prompt
    assert "in a noisy airport terminal" in prompt
    assert "with a strong French accent" in prompt


async def test_gemini_tts_handles_bracketed_acoustic_tags_and_style_config():
    from trial_worker.tts.gemini_tts import TtsStyleConfig

    client = FakeGenaiClient(audio_response(make_sine_pcm(100, 24_000)))
    adapter = GeminiTtsAdapter(client)

    style_cfg = TtsStyleConfig(role="courier", emotion="hurried", pace="fast-paced")
    raw_text = "[sighs] Look, I already gave you order ZO-4471KD [inhale] please check it"

    await adapter.synthesize(raw_text, GEMINI_PROFILE, style_config=style_cfg)

    contents = client.requests[0]["contents"]
    # Verify acoustic tags are stripped from the spoken text
    assert "[sighs]" not in contents
    assert "[inhale]" not in contents
    assert "Look, I already gave you order ZO-4471KD please check it" in contents

    # Verify acoustic hints and multi-dimensional styling are in the prompt
    assert "Speak as a hurried courier" in contents
    assert "with a fast-paced pace" in contents
    assert "with an audible sigh" in contents
    assert "with an audible sharp breath" in contents



# --------------------------------------------- fake Cloud TTS async client


@dataclass
class FakeSynthesizeResponse:
    audio_content: bytes = b""


class FakeTextToSpeechClient:
    def __init__(self, response: FakeSynthesizeResponse | Exception) -> None:
        self._response = response
        self.requests: list[Any] = []

    async def synthesize_speech(self, request: Any) -> FakeSynthesizeResponse:
        self.requests.append(request)
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


# ------------------------------------------------------- Chirp3Adapter unit


async def test_chirp_passes_voice_rate_and_16k_config_through():
    from google.cloud import texttospeech

    pcm = make_sine_pcm(200, SAMPLE_RATE_USER)
    client = FakeTextToSpeechClient(FakeSynthesizeResponse(audio_content=pcm))
    adapter = Chirp3Adapter(client)

    out = await adapter.synthesize("Hello", CHIRP_PROFILE)

    assert out == pcm  # raw (non-RIFF) audio_content returned as-is
    request = client.requests[0]
    assert request.input.text == "Hello"
    assert request.voice.name == "en-US-Chirp3-HD-Charon"
    assert request.voice.language_code == "en-US"
    assert request.audio_config.audio_encoding == texttospeech.AudioEncoding.LINEAR16
    assert request.audio_config.sample_rate_hertz == SAMPLE_RATE_USER
    assert request.audio_config.speaking_rate == pytest.approx(1.2)


async def test_chirp_strips_wav_header_when_present():
    import io
    import wave

    pcm = make_sine_pcm(100, SAMPLE_RATE_USER)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE_USER)
        wav.writeframes(pcm)
    client = FakeTextToSpeechClient(FakeSynthesizeResponse(audio_content=buf.getvalue()))

    out = await Chirp3Adapter(client).synthesize("Hello", CHIRP_PROFILE)

    assert out == pcm


async def test_chirp_omits_speaking_rate_when_unset():
    client = FakeTextToSpeechClient(FakeSynthesizeResponse(audio_content=b"\x00\x00"))
    profile = VoiceProfile(name="p", provider="chirp3_hd", voice_name="en-US-Chirp3-HD-Kore")

    await Chirp3Adapter(client).synthesize("Hello", profile)

    assert client.requests[0].audio_config.speaking_rate == 0.0  # proto default, not set


async def test_chirp_failure_raises_tts_error():
    client = FakeTextToSpeechClient(RuntimeError("unavailable"))

    with pytest.raises(TtsError, match="request failed"):
        await Chirp3Adapter(client).synthesize("Hello", CHIRP_PROFILE)


async def test_chirp_empty_audio_raises_tts_error():
    client = FakeTextToSpeechClient(FakeSynthesizeResponse(audio_content=b""))

    with pytest.raises(TtsError, match="no audio"):
        await Chirp3Adapter(client).synthesize("Hello", CHIRP_PROFILE)


# ------------------------------------------------------------ VoiceRegistry


def test_builtin_profiles_resolve():
    registry = VoiceRegistry()
    for name in (
        "en-neutral-f",
        "en-neutral-m",
        "en-accent-fr",
        "en-accent-in",
        "impatient",
        "patient-elderly",
        "en-realtime-m",
    ):
        profile = registry.get(name)
        assert profile.name == name
    assert registry.get("en-accent-fr").style_prompt == (
        "Speak English with a strong French accent"
    )
    assert registry.get("en-realtime-m").provider == "chirp3_hd"


def test_unknown_profile_raises_key_error():
    with pytest.raises(KeyError, match="unknown voice profile 'nope'"):
        VoiceRegistry().get("nope")


def test_register_adds_custom_profile():
    registry = VoiceRegistry()
    custom = VoiceProfile(name="en-accent-scots", provider="gemini_tts", voice_name="Puck")
    registry.register(custom)
    assert registry.get("en-accent-scots") is custom


def test_for_persona_default_when_no_hints():
    profile = VoiceRegistry().for_persona(Persona(persona_id="p1"))
    assert profile.name == "en-neutral-f"


def test_for_persona_impatient_maps_to_impatient_style():
    profile = VoiceRegistry().for_persona(Persona(persona_id="p2", patience="impatient"))
    assert profile.name == "impatient"


def test_for_persona_explicit_style_prompt_overrides():
    persona = Persona(
        persona_id="p3",
        patience="impatient",
        tts_style_prompt="Speak like a whispering caller in a library",
    )
    profile = VoiceRegistry().for_persona(persona)
    assert profile.style_prompt == "Speak like a whispering caller in a library"
    assert profile.name == "persona-p3"
    assert profile.provider == "gemini_tts"


# ------------------------------------------------- v0.9.0 voices + variants


def test_new_builtin_voices_resolve():
    registry = VoiceRegistry()
    indian = registry.get("en-in-f-conversational")
    assert indian.provider == "gemini_tts"
    assert indian.voice_name == "Puck"
    assert indian.style_prompt and "Indian-English" in indian.style_prompt

    elderly = registry.get("en-elderly-m")
    assert elderly.provider == "gemini_tts"
    assert elderly.voice_name == "Charon"
    assert elderly.style_prompt and "elderly" in elderly.style_prompt


def test_variant_for_trial_gemini_deterministic_and_varied():
    base = VoiceRegistry().get("en-accent-in")
    variants = [VoiceRegistry().variant_for_trial(base, seed) for seed in range(40)]

    # Deterministic per (profile, seed).
    assert all(v == VoiceRegistry().variant_for_trial(base, s) for s, v in enumerate(variants))
    # Identity fields untouched; the base profile is never mutated.
    assert all(
        v.name == base.name
        and v.provider == base.provider
        and v.voice_name == base.voice_name
        and v.language_code == base.language_code
        for v in variants
    )
    assert base.style_prompt == "Speak English with a strong Indian accent"
    # Style wording varies among 3 paraphrases; pace hints vary by seed.
    styles = {v.style_prompt for v in variants}
    assert len(styles) >= 3
    pace_words = {"faster", "slower"}
    hinted = [v for v in variants if any(w in (v.style_prompt or "") for w in pace_words)]
    unhinted = [v for v in variants if v.style_prompt and "slightly" not in v.style_prompt]
    assert hinted and unhinted  # both pace branches occur across seeds


def test_variant_for_trial_gemini_without_style_gets_pace_only():
    base = VoiceRegistry().get("en-neutral-f")
    seen = {VoiceRegistry().variant_for_trial(base, seed).style_prompt for seed in range(30)}
    # Either unchanged (pace=None) or a pure pace hint — never garbage.
    assert None in seen or all(s is None or "slightly" in s for s in seen)
    assert any(s and "slightly" in s for s in seen)  # some seed picks a hint


def test_variant_for_trial_chirp_jitters_speaking_rate():
    base = CHIRP_PROFILE  # speaking_rate=1.2
    rates = [VoiceRegistry().variant_for_trial(base, seed).speaking_rate for seed in range(50)]
    assert all(r is not None for r in rates)
    assert all(abs(r - 1.2) <= 1.2 * 0.08 + 1e-9 for r in rates)
    assert len(set(rates)) > 1  # actually jitters
    assert VoiceRegistry().variant_for_trial(base, 7) == VoiceRegistry().variant_for_trial(base, 7)

    unset = VoiceProfile(name="u", provider="chirp3_hd", voice_name="x")
    rate = VoiceRegistry().variant_for_trial(unset, 11).speaking_rate
    assert rate is not None and 0.92 <= rate <= 1.08  # nominal 1.0 ± 8%


def test_make_adapter_dispatches_by_provider():
    genai_client = FakeGenaiClient(FakeGenerateResponse())
    tts_client = FakeTextToSpeechClient(FakeSynthesizeResponse())

    adapter = make_adapter(GEMINI_PROFILE, genai_client=genai_client, tts_client=tts_client)
    assert isinstance(adapter, GeminiTtsAdapter)

    adapter = make_adapter(CHIRP_PROFILE, genai_client=genai_client, tts_client=tts_client)
    assert isinstance(adapter, Chirp3Adapter)


def test_make_adapter_missing_client_raises():
    with pytest.raises(ValueError, match="genai_client"):
        make_adapter(GEMINI_PROFILE)
    with pytest.raises(ValueError, match="tts_client"):
        make_adapter(CHIRP_PROFILE)


# ------------------------------------------------------- integration (real)


def _require_gcp() -> tuple[str, str]:
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION")
    if not project or not location:
        pytest.skip("GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION not set")
    try:
        import google.auth
        import google.auth.exceptions

        google.auth.default()
    except google.auth.exceptions.DefaultCredentialsError as exc:
        pytest.skip(f"no Application Default Credentials: {exc}")
    return project, location


@pytest.mark.integration
async def test_gemini_tts_real_synthesis():
    """Live check of the assumed response shape (inline_data in parts)."""
    project, location = _require_gcp()
    from google import genai

    client = genai.Client(vertexai=True, project=project, location=location)
    adapter = GeminiTtsAdapter(client)
    profile = VoiceRegistry().get("en-accent-fr")

    pcm = await adapter.synthesize("Hello, I need to change my flight.", profile)

    assert len(pcm) % 2 == 0
    assert pcm_duration_ms(pcm, SAMPLE_RATE_USER) > 300  # non-trivial speech


@pytest.mark.integration
async def test_chirp3_real_synthesis():
    _require_gcp()
    from google.cloud import texttospeech

    client = texttospeech.TextToSpeechAsyncClient()
    adapter = Chirp3Adapter(client)
    profile = VoiceRegistry().get("en-realtime-m")

    pcm = await adapter.synthesize("Hello, I need to change my flight.", profile)

    assert len(pcm) % 2 == 0
    assert pcm_duration_ms(pcm, SAMPLE_RATE_USER) > 300


def test_hindi_natural_profile_is_style_prompted_gemini() -> None:
    """The Zomato caller default: Gemini-TTS with a conversational style
    prompt (the Chirp profile has no style control and reads like a script)."""
    profile = VoiceRegistry().get("hi-in-natural-f")
    assert profile.provider == "gemini_tts"
    assert profile.language_code == "hi-IN"
    assert profile.style_prompt and "phone call" in profile.style_prompt


# ------------------------------------------------ GeminiTtsAdapter streaming


class FakeStreamingGenaiClient(FakeGenaiClient):
    """Adds ``generate_content_stream`` yielding one response per block."""

    def __init__(self, blocks: list[bytes], mime_type: str = "audio/pcm;rate=24000") -> None:
        super().__init__(audio_response(b"".join(blocks), mime_type))
        self._blocks = blocks
        self._mime = mime_type

    async def generate_content_stream(self, **kwargs: Any):
        self.requests.append(kwargs)

        async def _gen():
            for block in self._blocks:
                yield audio_response(block, self._mime)

        return _gen()


async def test_gemini_stream_yields_incrementally_and_matches_full_synthesis():
    """Streamed output must byte-match the non-streaming path (cumulative
    resample with a guarded stable prefix), arriving in >1 block."""
    pcm_24k = make_sine_pcm(1200, 24_000)
    third = len(pcm_24k) // 3 // 2 * 2
    blocks = [pcm_24k[:third], pcm_24k[third : 2 * third], pcm_24k[2 * third :]]
    client = FakeStreamingGenaiClient(blocks)
    adapter = GeminiTtsAdapter(client)

    streamed: list[bytes] = []
    async for out in adapter.synthesize_stream("नमस्ते", GEMINI_PROFILE):
        streamed.append(out)

    full = await GeminiTtsAdapter(FakeGenaiClient(audio_response(pcm_24k))).synthesize(
        "नमस्ते", GEMINI_PROFILE
    )
    assert len(streamed) > 1  # incremental, not one lump
    assert b"".join(streamed) == full


async def test_gemini_stream_no_audio_raises():
    client = FakeStreamingGenaiClient([])
    adapter = GeminiTtsAdapter(client)
    with pytest.raises(TtsError):
        async for _ in adapter.synthesize_stream("hi", GEMINI_PROFILE):
            pass
