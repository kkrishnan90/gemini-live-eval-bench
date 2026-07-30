"""Real-Vertex judge smoke tests (spec §9.8) — cheap on purpose.

Requires GOOGLE_CLOUD_PROJECT and working ADC; judges resolve on the GLOBAL
endpoint (findings.md). Deselected in CI via ``-m "not integration"``.
"""

from __future__ import annotations

import io
import os
import re
import wave

import pytest
from eval_judges import judges as J

pytestmark = pytest.mark.integration


def _make_client():
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project:
        pytest.skip("GOOGLE_CLOUD_PROJECT not set")
    try:
        import google.auth
        import google.auth.exceptions

        google.auth.default()
    except google.auth.exceptions.DefaultCredentialsError as exc:
        pytest.skip(f"no Application Default Credentials: {exc}")
    from google import genai

    # Judge/text/TTS models resolve on the GLOBAL Vertex endpoint.
    return genai.Client(vertexai=True, project=project, location="global")


TINY_TRACE = "\n".join(
    [
        "user: hi, I want to cancel my booking QF7HK2",
        "agent: happy to help. can you confirm the code?",
        "user: it's Q F 7 H K 2",
        "tool_call: cancel_booking(code='QF7HK2')",
        "tool_response: cancelled, full refund",
        "agent: done — cancelled with a full refund. anything else?",
        "user: no, that's all. goodbye!",
        "agent: goodbye!",
        "user: [end_call reason=goal_resolved]",
    ]
)


async def test_behavioral_fidelity_real_call():
    client = _make_client()
    judge = J.behavioral_fidelity(client)
    verdict = await judge.judge(
        goal="Cancel booking QF7HK2.",
        decision_tree="1. If asked to confirm the code: spell it out.",
        tools="cancel_booking(code)",
        conversation_trace=TINY_TRACE,
    )
    # A clean, cooperative trace must not trip any corruption flag.
    assert verdict.overall_valid is True
    assert not any(verdict.flags.values())
    assert verdict.rationale.strip()
    assert verdict.result.usage.get("total_token_count", 0) > 0


def _pcm_to_wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return buf.getvalue()


async def _synthesize_wav(client, text: str) -> bytes:
    """~1 s of Gemini-TTS speech, WAV-wrapped (kept tiny to stay cheap)."""
    from google.genai import types

    response = await client.aio.models.generate_content(
        model="gemini-2.5-flash-tts",
        contents=text,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore")
                )
            ),
        ),
    )
    pcm = b""
    rate = 24_000
    for candidate in response.candidates or []:
        for part in candidate.content.parts or []:
            if part.inline_data and part.inline_data.data:
                pcm += part.inline_data.data
                match = re.search(r"rate=(\d+)", part.inline_data.mime_type or "")
                if match:
                    rate = int(match.group(1))
    assert pcm, "TTS returned no audio"
    return _pcm_to_wav(pcm, rate)


async def test_user_speech_fidelity_real_audio_call():
    client = _make_client()
    intended = "My code is A B 1 2."
    wav = await _synthesize_wav(client, intended)

    judge = J.user_speech_fidelity(client)
    rating = await judge.judge(intended_text=intended, audio=[(wav, "audio/wav")])

    # Clean synthesis of its own intended text: entities must be intact.
    assert rating.rating >= 2, f"unexpected gate-3 fail: {rating.analysis}"
    assert rating.entity_issues == []
    assert rating.result.rationale_first is True
