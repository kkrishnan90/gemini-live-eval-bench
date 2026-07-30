"""TTS adapter contract for the user simulator voice (spec §3, §7.4, §11.1).

The bench abstracts the TTS provider behind one interface —
``synthesize(text, voice_profile) -> PCM`` — so the primary/fallback choice
(Gemini-TTS for style control vs Cloud TTS Chirp 3: HD for realtime
streaming) is a per-run configuration flag, not an architectural change.

Contract: every adapter returns **16 kHz, 16-bit little-endian, mono PCM**
(``audiobus.SAMPLE_RATE_USER``), ready for the uphill audio bus
(``resample_to_16k → chunk_pcm → perturbation chain → Pacer``). Adapters own
any resampling from their provider's native rate (Gemini-TTS emits 24 kHz)
via ``audiobus.uplink.resample_to_16k``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable


class TtsError(Exception):
    """Synthesis failed: provider error, or empty/malformed response."""


@dataclass(frozen=True, slots=True)
class VoiceProfile:
    """One entry of the voice/style profile registry (spec §11.1 accent axis).

    ``provider`` selects the adapter: ``"gemini_tts"`` (primary — style is
    natural-language controlled via ``style_prompt``) or ``"chirp3_hd"``
    (fallback — realtime/streaming, no style prompt support).
    """

    name: str
    provider: Literal["gemini_tts", "chirp3_hd"]
    voice_name: str
    style_prompt: str | None = None
    language_code: str = "en-US"
    speaking_rate: float | None = None


@runtime_checkable
class TtsAdapter(Protocol):
    """Provider-agnostic synthesis interface (spec §3 decision rule)."""

    async def synthesize(self, text: str, profile: VoiceProfile) -> bytes:
        """Synthesize ``text`` and return 16 kHz 16-bit LE mono PCM bytes."""
        ...
