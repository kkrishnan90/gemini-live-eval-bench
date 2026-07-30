"""Voice/style profile registry — the ACCENT axis lives here (spec §11.1).

Accents and vocal styles are independently controllable perturbation axes:
a different Gemini-TTS voice + style prompt with the persona held fixed.
The registry ships a starter set (≥2 accents + persona styles, per spec) and
users extend it per market — with Gemini-TTS style prompting each new accent
is a one-line change.

The *persona → voice profile* mapping (``for_persona``) is part of the
scenario contract (spec §7.4): behavioral variation (persona/brain prompt)
and acoustic variation (voice profile) stay independently controlled.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from eval_schemas import Persona

from trial_worker.tts.base import TtsAdapter, VoiceProfile
from trial_worker.tts.chirp3 import Chirp3Adapter
from trial_worker.tts.gemini_tts import GeminiTtsAdapter

DEFAULT_PROFILE_NAME = "en-neutral-f"

#: Built-in starter set. Gemini prebuilt voice names (Kore/Charon/Aoede/...)
#: are the documented Gemini-TTS voices; the Chirp entry uses a Cloud TTS
#: Chirp 3: HD voice id.
_BUILTINS: tuple[VoiceProfile, ...] = (
    # Neutral US-English female — the bench default when a persona carries
    # no voice hints. Baseline for every accent/style A/B.
    VoiceProfile(name="en-neutral-f", provider="gemini_tts", voice_name="Kore"),
    # Neutral US-English male — second neutral baseline, controls for
    # voice-gender effects independently of accent/style.
    VoiceProfile(name="en-neutral-m", provider="gemini_tts", voice_name="Charon"),
    # Accent axis #1: English with a strong French accent (style-prompted).
    VoiceProfile(
        name="en-accent-fr",
        provider="gemini_tts",
        voice_name="Aoede",
        style_prompt="Speak English with a strong French accent",
    ),
    # Accent axis #2: English with a strong Indian accent (style-prompted).
    VoiceProfile(
        name="en-accent-in",
        provider="gemini_tts",
        voice_name="Kore",
        style_prompt="Speak English with a strong Indian accent",
    ),
    # Persona style: impatient caller — fast, clipped, audibly annoyed.
    # Pairs with the `patience="impatient"` persona axis.
    VoiceProfile(
        name="impatient",
        provider="gemini_tts",
        voice_name="Fenrir",
        style_prompt="Speak like an impatient, hurried caller who is audibly annoyed",
    ),
    # Persona style: patient elderly caller — slow, calm, deliberate.
    VoiceProfile(
        name="patient-elderly",
        provider="gemini_tts",
        voice_name="Charon",
        style_prompt="Speak like a calm, patient elderly caller, slowly and deliberately",
    ),
    # Chirp 3: HD realtime fallback voice (§3 decision rule) — no style
    # prompt support; use for tight-latency / barge-in runs.
    VoiceProfile(
        name="en-realtime-m",
        provider="chirp3_hd",
        voice_name="en-US-Chirp3-HD-Charon",
    ),
    VoiceProfile(
        name="hi-in-realtime-f",
        provider="chirp3_hd",
        voice_name="hi-IN-Chirp3-HD-Aoede",
        language_code="hi-IN",
    ),
    # Hindi natural-conversation default (§3 primary): style-prompted
    # Gemini-TTS so the caller sounds like a person on a phone, not a
    # narrator. Barge-in runs still use `hi-in-realtime-f` (§3 rule #2:
    # they need audio before full-utterance synthesis completes).
    VoiceProfile(
        name="hi-in-natural-f",
        provider="gemini_tts",
        voice_name="Aoede",
        language_code="hi-IN",
        style_prompt=(
            "Speak like a real person on a casual phone call, in natural "
            "colloquial Hindi: relaxed everyday pace, spontaneous "
            "conversational tone with small natural hesitations — never "
            "like reading a script or a news bulletin"
        ),
    ),
)


class VoiceRegistry:
    """Named ``VoiceProfile`` store, pre-loaded with the built-in starter set."""

    def __init__(self, *, include_builtins: bool = True) -> None:
        self._profiles: dict[str, VoiceProfile] = {}
        if include_builtins:
            for profile in _BUILTINS:
                self._profiles[profile.name] = profile

    def get(self, name: str) -> VoiceProfile:
        """Look up a profile by name; raises KeyError with the known names."""
        try:
            return self._profiles[name]
        except KeyError:
            known = ", ".join(sorted(self._profiles))
            raise KeyError(f"unknown voice profile {name!r} (known: {known})") from None

    def register(self, profile: VoiceProfile) -> None:
        """Add or replace a profile (users extend the accent set per market)."""
        self._profiles[profile.name] = profile

    def names(self) -> list[str]:
        return sorted(self._profiles)

    def for_persona(self, persona: Persona) -> VoiceProfile:
        """Map a persona's voice hints to a profile (spec §7.4).

        Precedence:
        1. ``persona.tts_style_prompt`` — the scenario supplied an explicit
           style: derive a profile from the default voice with that prompt.
        2. ``persona.patience == "impatient"`` — the built-in impatient style.
        3. The neutral default (``en-neutral-f``).
        """
        if persona.tts_style_prompt:
            base = self.get(DEFAULT_PROFILE_NAME)
            return replace(
                base,
                name=f"persona-{persona.persona_id}",
                style_prompt=persona.tts_style_prompt,
            )
        if persona.patience == "impatient" and "impatient" in self._profiles:
            return self.get("impatient")
        return self.get(DEFAULT_PROFILE_NAME)


def make_adapter(
    profile: VoiceProfile,
    *,
    genai_client: Any = None,
    tts_client: Any = None,
) -> TtsAdapter:
    """Build the adapter for ``profile.provider`` (§3 primary/fallback rule).

    ``genai_client`` backs ``gemini_tts`` profiles; ``tts_client`` (a
    ``texttospeech.TextToSpeechAsyncClient``) backs ``chirp3_hd`` profiles.
    Raises ValueError when the required client is missing.
    """
    if profile.provider == "gemini_tts":
        if genai_client is None:
            raise ValueError(f"profile {profile.name!r} needs genai_client (provider gemini_tts)")
        return GeminiTtsAdapter(genai_client)
    if profile.provider == "chirp3_hd":
        if tts_client is None:
            raise ValueError(f"profile {profile.name!r} needs tts_client (provider chirp3_hd)")
        return Chirp3Adapter(tts_client)
    raise ValueError(f"unknown TTS provider {profile.provider!r}")  # pragma: no cover
