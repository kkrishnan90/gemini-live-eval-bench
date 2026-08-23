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

import random
from dataclasses import replace
from typing import Any

from eval_schemas import Persona

from trial_worker.tts.base import TtsAdapter, VoiceProfile
from trial_worker.tts.chirp3 import Chirp3Adapter
from trial_worker.tts.gemini_tts import GeminiTtsAdapter

DEFAULT_PROFILE_NAME = "en-neutral-f"

#: Coupled persona-behavior presets (G2): one persona id each, coupling brain
#: prompt style + voice profile + turn-policy params. ``gap_range_ms`` feeds
#: :func:`trial_worker.simulator.policy.gap_range_for_persona` (preset ids
#: take precedence over the patience mapping); ``think_bias`` and
#: ``disfluency_intensity`` are consumed by the worker wiring. Keys are
#: matched as substrings of ``persona.persona_id``.
PERSONA_BEHAVIOR_PRESETS: dict[str, dict[str, Any]] = {
    "aggressive-impatient": {"gap_range_ms": (80, 200)},
    "elderly-slow": {"gap_range_ms": (900, 2200), "think_bias": True},
    "forgetful-disorganized": {"disfluency_intensity": 2.0},
}

#: Per-trial style-wording paraphrases (B5): same intent, different wording so
#: repeated synthesis does not reset into one identical style prefix.
_STYLE_PARAPHRASES: tuple[Any, ...] = (
    lambda s: s,
    lambda s: f"{s}. Keep it natural and conversational",
    lambda s: f"In a relaxed, conversational tone: {s}",
)

#: Pace hints embedded into the style prompt (chosen by seed; None = no hint).
_PACE_HINTS: tuple[str | None, ...] = (
    "speak slightly faster",
    "speak slightly slower",
    None,
)

#: Chirp3 speaking-rate jitter amplitude (D-BARGEIN companion: B5).
_CHIRP_RATE_JITTER = 0.08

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
    # G2 coupled preset voices — one per PERSONA_BEHAVIOR_PRESETS id so the
    # persona id couples prompt behavior + policy params + TTS delivery.
    # aggressive-impatient: fast gaps, interrupts; audibly frustrated clipping.
    VoiceProfile(
        name="aggressive-impatient",
        provider="gemini_tts",
        voice_name="Fenrir",
        style_prompt=(
            "Speak like a fast, clipped, frustrated caller in a hurry: curt "
            "impatient bursts, audible irritation, no patience for hold-ups"
        ),
    ),
    # elderly-slow: long think pauses, asks for repeats; slow and deliberate.
    VoiceProfile(
        name="elderly-slow",
        provider="gemini_tts",
        voice_name="Charon",
        style_prompt=(
            "Speak like an elderly caller, slowly and deliberately: unhurried "
            "measured pace with gentle pauses between phrases"
        ),
    ),
    # forgetful-disorganized: false starts, self-corrections; scattered, unsure.
    VoiceProfile(
        name="forgetful-disorganized",
        provider="gemini_tts",
        voice_name="Puck",
        style_prompt=(
            "Speak like a scattered, unsure caller who keeps losing their "
            "train of thought: hesitant starts, trailing off, self-correcting"
        ),
    ),
    # Warm conversational Indian-English female caller (v0.9.0): natural
    # everyday-conversation delivery rather than scripted narration.
    VoiceProfile(
        name="en-in-f-conversational",
        provider="gemini_tts",
        voice_name="Puck",
        style_prompt=(
            "Speak English like a warm, friendly Indian-English caller in an "
            "everyday conversation: natural relaxed pace, expressive but "
            "casual — never like reading a script or a news bulletin"
        ),
    ),
    # Calm elderly male caller (v0.9.0): unhurried and gentle.
    VoiceProfile(
        name="en-elderly-m",
        provider="gemini_tts",
        voice_name="Charon",
        style_prompt=(
            "Speak like a calm elderly man on a phone call: gentle, measured "
            "pace with natural pauses"
        ),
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
        2. ``PERSONA_BEHAVIOR_PRESETS`` id substring match (G2) — a persona
           whose ``persona_id`` contains e.g. ``aggressive-impatient`` gets
           that preset's coupled voice + delivery style.
        3. ``persona.patience == "impatient"`` — the built-in impatient style.
        4. The neutral default (``en-neutral-f``).
        """
        if persona.tts_style_prompt:
            base = self.get(DEFAULT_PROFILE_NAME)
            return replace(
                base,
                name=f"persona-{persona.persona_id}",
                style_prompt=persona.tts_style_prompt,
            )
        for preset_id in PERSONA_BEHAVIOR_PRESETS:
            if preset_id in persona.persona_id and preset_id in self._profiles:
                return self.get(preset_id)
        if persona.patience == "impatient" and "impatient" in self._profiles:
            return self.get("impatient")
        return self.get(DEFAULT_PROFILE_NAME)

    def variant_for_trial(self, profile: VoiceProfile, seed: int) -> VoiceProfile:
        """Deterministically jitter a profile for one trial (plan B5).

        Same (profile, seed) => same variant; different seeds vary among three
        style-wording paraphrases and embed a pace hint ("speak slightly
        faster"/"slower"/none) into gemini_tts profiles so per-turn re-synthesis
        does not reset into an identical delivery. chirp3_hd profiles have no
        style control — they get ±8% speaking-rate jitter on the existing
        ``speaking_rate`` field instead (nominal 1.0 when unset). The base
        profile and ``for_persona`` precedence are never modified.
        """
        rng = random.Random(seed)
        if profile.provider == "chirp3_hd":
            nominal = profile.speaking_rate if profile.speaking_rate else 1.0
            rate = nominal * (1.0 + rng.uniform(-_CHIRP_RATE_JITTER, _CHIRP_RATE_JITTER))
            return replace(profile, speaking_rate=round(rate, 3))

        paraphrase = rng.choice(_STYLE_PARAPHRASES)
        pace = rng.choice(_PACE_HINTS)
        pieces = [paraphrase(profile.style_prompt)] if profile.style_prompt else []
        if pace:
            pieces.append(pace)
        return replace(profile, style_prompt="; ".join(pieces) if pieces else None)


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
