"""Cloud TTS Chirp 3: HD adapter — the realtime/streaming FALLBACK (spec §3).

Use when the run needs speech before full-utterance synthesis completes:
tight end-to-end latency realism, mid-utterance user-side barge-ins, or
regional availability constraints (§3 decision rule). No natural-language
style prompt — accent/style variation on this path comes from the voice
name itself (e.g. ``en-US-Chirp3-HD-Charon``).

The bench default paces one fully synthesized turn at wall-clock rate, so
non-streaming ``synthesize_speech`` is sufficient here.

TODO(Phase 11 barge-in): add a ``streaming_synthesize`` path using
``TextToSpeechAsyncClient.streaming_synthesize`` (bidi streaming, lowest
time-to-first-byte) so mid-utterance barge-in triggers (§11.4) can start
emitting audio before synthesis completes.
"""

from __future__ import annotations

from typing import Any

from audiobus import SAMPLE_RATE_USER

from trial_worker.tts.base import TtsError, VoiceProfile

# Cloud TTS LINEAR16 audio_content is a WAV container; the raw PCM follows
# the RIFF "data" chunk header.
_RIFF_MAGIC = b"RIFF"


class Chirp3Adapter:
    """Per-turn synthesis via ``google.cloud.texttospeech`` (async client).

    Requests LINEAR16 at 16 kHz directly (``AudioConfig.sample_rate_hertz``),
    so no resampling is needed; ``profile.speaking_rate`` maps to the native
    ``speaking_rate`` field.
    """

    def __init__(self, tts_client: Any) -> None:
        self._client = tts_client

    async def synthesize(self, text: str, profile: VoiceProfile) -> bytes:
        """Synthesize ``text`` with ``profile`` → 16 kHz 16-bit LE mono PCM."""
        from google.cloud import texttospeech

        audio_config_kwargs: dict[str, Any] = {
            "audio_encoding": texttospeech.AudioEncoding.LINEAR16,
            "sample_rate_hertz": SAMPLE_RATE_USER,
        }
        if profile.speaking_rate is not None:
            audio_config_kwargs["speaking_rate"] = profile.speaking_rate

        request = texttospeech.SynthesizeSpeechRequest(
            input=texttospeech.SynthesisInput(text=text),
            voice=texttospeech.VoiceSelectionParams(
                language_code=profile.language_code,
                name=profile.voice_name,
            ),
            audio_config=texttospeech.AudioConfig(**audio_config_kwargs),
        )
        try:
            response = await self._client.synthesize_speech(request=request)
        except Exception as exc:
            raise TtsError(f"Chirp 3: HD request failed for profile {profile.name!r}") from exc

        audio = getattr(response, "audio_content", None)
        if not audio:
            raise TtsError(f"Chirp 3: HD returned no audio for profile {profile.name!r}")
        return _strip_wav_header(audio)


def _strip_wav_header(audio: bytes) -> bytes:
    """Return raw PCM: LINEAR16 responses arrive WAV-wrapped (RIFF header).

    Bytes without a RIFF magic are returned as-is (already raw PCM).
    """
    if not audio.startswith(_RIFF_MAGIC):
        return audio
    idx = audio.find(b"data", 12)
    if idx < 0 or idx + 8 > len(audio):
        raise TtsError("Chirp 3: HD returned a malformed WAV container (no data chunk)")
    return audio[idx + 8 :]
