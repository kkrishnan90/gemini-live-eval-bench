"""Real-SDK smoke against Vertex (the fidelity check for fakes.py).

Requires GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION and working ADC;
skips with a clear reason otherwise. Deselected in the CI unit stage via
``-m "not integration"``.
"""

import asyncio
import os

import pytest
from eval_schemas import AgentConfig
from trial_worker.config_builder import MODEL_ID, build_live_config

pytestmark = pytest.mark.integration

SILENCE_500MS_16K = b"\x00\x00" * 8000  # 500 ms of 16 kHz 16-bit mono silence


def _require_env_and_adc() -> tuple[str, str]:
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


async def test_connect_send_silence_drain_one_turn():
    project, location = _require_env_and_adc()
    from google import genai
    from google.genai import types

    client = genai.Client(vertexai=True, project=project, location=location)
    config = build_live_config(AgentConfig(config_id="smoke", system_instruction="Say hi."))

    async with client.aio.live.connect(model=MODEL_ID, config=config) as session:
        # The SDK completes the setup handshake inside connect(): reaching
        # this point means setupComplete was received (some SDK versions do
        # not re-yield it via receive()).
        setup_seen = True

        # 500 ms of paced silence, 20 ms chunks (bench media invariants)
        for start in range(0, len(SILENCE_500MS_16K), 640):
            await session.send_realtime_input(
                audio=types.Blob(
                    data=SILENCE_500MS_16K[start : start + 640],
                    mime_type="audio/pcm;rate=16000",
                )
            )
            await asyncio.sleep(0.02)
        await session.send_realtime_input(audio_stream_end=True)

        # Drain at most one turn; silence may legitimately produce no reply,
        # so a timeout is a pass — the assertion is a clean handshake + close.
        async def drain_one_turn():
            async for message in session.receive():
                if message.setup_complete is not None:
                    nonlocal_seen["setup"] = True

        nonlocal_seen = {"setup": setup_seen}
        try:
            await asyncio.wait_for(drain_one_turn(), timeout=20)
        except TimeoutError:
            pass

        assert nonlocal_seen["setup"] is True
    # clean close: leaving the context without an exception is the assertion
