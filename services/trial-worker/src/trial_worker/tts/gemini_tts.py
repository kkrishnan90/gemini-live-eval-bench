"""Gemini-TTS adapter — the bench's PRIMARY simulator voice (spec §3).

Why primary: Gemini-TTS style is **natural-language controlled** — the style
instruction ("Speak English with a strong French accent", "impatient elderly
caller") is plain text prepended to the input, which makes every accent and
behavior perturbation a one-line registry change (spec §11.1). The bench
synthesizes one user turn at a time and paces it at wall-clock rate, so
per-turn request/response synthesis is sufficient (streaming is the Chirp
fallback's job, §3 decision rule).

Response-shape note (flagged for live verification): this adapter is written
against the documented google-genai types — audio comes back as
``response.candidates[*].content.parts[*].inline_data.data`` (raw PCM,
``audio/pcm`` mime type, typically 24 kHz; ``rate=NNNNN`` may be present in
the mime type). The exact shape could not be live-verified from the build
sandbox (no Vertex access); ``tests/test_tts.py`` carries an
``@pytest.mark.integration`` real-API test that confirms it against Vertex.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from audiobus.uplink import resample_to_16k

from trial_worker.tts.base import TtsError, VoiceProfile

DEFAULT_GEMINI_TTS_MODEL = "gemini-2.5-flash-tts"

# Gemini-TTS native output rate when the mime type doesn't say otherwise.
_DEFAULT_OUTPUT_RATE = 24_000

#: 16 kHz output samples held back per streaming yield: the polyphase filter
#: may still revise this many tail samples once more input context arrives.
_STREAM_GUARD_SAMPLES = 1_024

_RATE_RE = re.compile(r"rate=(\d+)")
_BRACKETED_TAG_RE = re.compile(r"\[([a-zA-Z\s]+)\]")

_TAG_STYLE_HINTS: dict[str, str] = {
    "sighs": "with an audible sigh",
    "sigh": "with an audible sigh",
    "inhale": "with an audible sharp breath",
    "clears throat": "clearing throat before speaking",
    "clear throat": "clearing throat before speaking",
    "laughs": "chuckling naturally",
    "gasp": "with a slight gasp",
    "pause": "with a brief natural pause",
}


@dataclass
class TtsStyleConfig:
    """Multi-dimensional style prompt configuration for Gemini-TTS.

    Supports orthogonal dimensions of vocal styling:
      - role: persona / identity (e.g. "elderly caller", "busy professional")
      - emotion: affective disposition (e.g. "frustrated", "confused", "hurried", "relieved", "calm")
      - pace: cadence and rate (e.g. "fast-paced, rushing", "slow, deliberate")
      - acoustic_environment: acoustic scene context (e.g. "calling from a noisy street", "airport terminal")
      - accent: regional / language accent (e.g. "strong French accent", "Indian English accent")
      - custom_prompt: explicit natural language directive overriding or augmenting dimensions
    """

    role: str | None = None
    emotion: str | None = None
    pace: str | None = None
    acoustic_environment: str | None = None
    accent: str | None = None
    custom_prompt: str | None = None

    def compose_prompt(self, base_prompt: str | None = None) -> str | None:
        """Compose all active dimensions into a cohesive natural-language style prompt."""
        parts: list[str] = []

        lead = self.custom_prompt or base_prompt
        if lead:
            parts.append(lead.rstrip(".:;,"))

        descriptors: list[str] = []
        if self.emotion:
            descriptors.append(self.emotion)
        if self.role:
            descriptors.append(self.role)
        if descriptors:
            role_desc = f"Speak as a {' '.join(descriptors)}"
            if not lead or role_desc.lower() not in lead.lower():
                parts.append(role_desc)

        if self.pace:
            pace_desc = f"with a {self.pace} pace"
            if not lead or self.pace.lower() not in lead.lower():
                parts.append(pace_desc)

        if self.acoustic_environment:
            env_desc = f"in a {self.acoustic_environment}"
            if not lead or self.acoustic_environment.lower() not in lead.lower():
                parts.append(env_desc)

        if self.accent:
            accent_desc = f"with a {self.accent}"
            if not lead or self.accent.lower() not in lead.lower():
                parts.append(accent_desc)

        if not parts:
            return None
        return ", ".join(parts)


def _process_text_and_style(
    text: str,
    profile: VoiceProfile,
    style_config: TtsStyleConfig | None = None,
) -> tuple[str, str | None]:
    """Extract bracketed acoustic tags; compose multi-dimensional style prompt."""
    found_tags = _BRACKETED_TAG_RE.findall(text)
    tag_instructions: list[str] = []
    for tag in found_tags:
        cleaned_tag = tag.strip().lower()
        hint = _TAG_STYLE_HINTS.get(cleaned_tag, f"naturally expressing {cleaned_tag}")
        if hint not in tag_instructions:
            tag_instructions.append(hint)

    # Remove bracketed tags from the spoken text so TTS does not read them literally
    clean_text = _BRACKETED_TAG_RE.sub("", text)
    clean_text = re.sub(r"[ \t]+", " ", clean_text).strip()

    config = style_config or TtsStyleConfig()
    composed_style = config.compose_prompt(profile.style_prompt)

    if tag_instructions:
        cue_style = f"Speak {', '.join(tag_instructions)}"
        if composed_style:
            composed_style = f"{composed_style}, {cue_style}"
        else:
            composed_style = cue_style

    return clean_text, composed_style


class GeminiTtsAdapter:
    """Per-turn synthesis via the google-genai ``generate_content`` surface.

    The model id is a constructor parameter (config-overridable, e.g.
    ``gemini-2.5-pro-tts`` for maximum expressiveness) — pin it in run
    metadata like every other model version (spec §3).

    ``VoiceProfile.speaking_rate`` has no dedicated Gemini-TTS request field;
    pace is controlled through the natural-language style prompt instead
    (e.g. "speak slowly"), so this adapter ignores it.
    """

    def __init__(self, genai_client: Any, model_id: str = DEFAULT_GEMINI_TTS_MODEL) -> None:
        self._client = genai_client
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    async def synthesize(
        self,
        text: str,
        profile: VoiceProfile,
        *,
        style_config: TtsStyleConfig | None = None,
    ) -> bytes:
        """Synthesize ``text`` with ``profile`` → 16 kHz 16-bit LE mono PCM."""
        from google.genai import types

        clean_text, style_prompt = _process_text_and_style(text, profile, style_config)
        contents = f"{style_prompt}: {clean_text}" if style_prompt else clean_text

        config = types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=profile.voice_name,
                    )
                ),
                language_code=profile.language_code,
            ),
        )
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model_id,
                contents=contents,
                config=config,
            )
        except Exception as exc:  # provider/transport errors → one bench error type
            raise TtsError(f"Gemini-TTS request failed for profile {profile.name!r}") from exc

        pcm, rate = _extract_inline_audio(response)
        if not pcm:
            raise TtsError(
                f"Gemini-TTS returned no inline audio for profile {profile.name!r} "
                f"(model {self._model_id!r})"
            )
        return resample_to_16k(pcm, rate)

    async def synthesize_stream(
        self,
        text: str,
        profile: VoiceProfile,
        *,
        style_config: TtsStyleConfig | None = None,
    ) -> AsyncIterator[bytes]:
        """Streaming synthesis: yield 16 kHz PCM blocks as audio is generated.

        Blocks become available at generation speed instead of after the full
        utterance — the pacer can start the uplink after a safety prefill, so
        the caller's response gap shrinks to roughly time-to-first-audio.

        Resampling detail: ``resample_poly`` is stateless, so each yield
        re-resamples the cumulative 24 kHz buffer and emits only the newly
        stable prefix (holding back ``_STREAM_GUARD_SAMPLES`` that the filter
        could still revise with future context). Utterances are seconds long,
        so the cumulative cost is negligible and block joins stay seamless.
        """
        from google.genai import types

        clean_text, style_prompt = _process_text_and_style(text, profile, style_config)
        contents = f"{style_prompt}: {clean_text}" if style_prompt else clean_text

        config = types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=profile.voice_name,
                    )
                ),
                language_code=profile.language_code,
            ),
        )
        try:
            stream = await self._client.aio.models.generate_content_stream(
                model=self._model_id,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            raise TtsError(
                f"Gemini-TTS stream request failed for profile {profile.name!r}"
            ) from exc

        raw = bytearray()
        rate: int | None = None
        emitted = 0  # bytes of 16 kHz output already yielded
        got_audio = False
        try:
            async for chunk in stream:
                pcm, chunk_rate = _extract_inline_audio(chunk)
                if not pcm:
                    continue
                got_audio = True
                rate = rate or chunk_rate
                raw += pcm
                out = resample_to_16k(bytes(raw), rate)
                stable = max(0, len(out) - _STREAM_GUARD_SAMPLES * 2)
                stable -= stable % 2  # int16 alignment
                if stable > emitted:
                    yield out[emitted:stable]
                    emitted = stable
        except Exception as exc:
            raise TtsError(f"Gemini-TTS stream failed for profile {profile.name!r}") from exc
        if not got_audio:
            raise TtsError(
                f"Gemini-TTS stream returned no inline audio for profile {profile.name!r} "
                f"(model {self._model_id!r})"
            )
        out = resample_to_16k(bytes(raw), rate or _DEFAULT_OUTPUT_RATE)
        if len(out) > emitted:
            yield out[emitted:]


def _extract_inline_audio(response: Any) -> tuple[bytes, int]:
    """Concatenate inline audio bytes from candidate content parts.

    Returns ``(pcm, sample_rate)``; rate is parsed from a ``rate=NNNNN``
    mime-type parameter when present, else the documented 24 kHz default.
    """
    pcm = b""
    rate = _DEFAULT_OUTPUT_RATE
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            inline = getattr(part, "inline_data", None)
            data = getattr(inline, "data", None)
            if not data:
                continue
            pcm += data
            mime = getattr(inline, "mime_type", None) or ""
            match = _RATE_RE.search(mime)
            if match:
                rate = int(match.group(1))
    return pcm, rate
