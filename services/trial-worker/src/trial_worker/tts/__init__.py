"""Simulator TTS adapter layer (spec §3, §7.4, §11.1).

Primary: Gemini-TTS (natural-language style control). Fallback: Cloud TTS
Chirp 3: HD (realtime/streaming). All adapters return 16 kHz 16-bit LE mono
PCM ready for the uphill audio bus.
"""

from trial_worker.tts.base import TtsAdapter, TtsError, VoiceProfile
from trial_worker.tts.chirp3 import Chirp3Adapter
from trial_worker.tts.gemini_tts import (
    DEFAULT_GEMINI_TTS_MODEL,
    GeminiTtsAdapter,
    TtsStyleConfig,
)
from trial_worker.tts.registry import DEFAULT_PROFILE_NAME, VoiceRegistry, make_adapter

__all__ = [
    "DEFAULT_GEMINI_TTS_MODEL",
    "DEFAULT_PROFILE_NAME",
    "Chirp3Adapter",
    "GeminiTtsAdapter",
    "TtsAdapter",
    "TtsError",
    "TtsStyleConfig",
    "VoiceProfile",
    "VoiceRegistry",
    "make_adapter",
]
