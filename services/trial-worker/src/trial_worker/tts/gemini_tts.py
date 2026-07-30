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

    async def synthesize(self, text: str, profile: VoiceProfile) -> bytes:
        """Synthesize ``text`` with ``profile`` → 16 kHz 16-bit LE mono PCM."""
        from google.genai import types

        contents = text
        if profile.style_prompt:
            # Gemini-TTS style control is natural language: the instruction
            # is simply prepended to the text to speak.
            contents = f"{profile.style_prompt}: {text}"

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

    async def synthesize_stream(self, text: str, profile: VoiceProfile) -> AsyncIterator[bytes]:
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

        contents = text
        if profile.style_prompt:
            contents = f"{profile.style_prompt}: {text}"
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
