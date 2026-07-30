"""Cloud STT v2 integration test (5.5): skipped without ADC / the live WAV."""

from pathlib import Path

import pytest
from eval_metrics import stt_transcribe_wav

pytestmark = pytest.mark.integration

AGENT_WAV = Path(__file__).parents[3] / "artifacts" / "live-trial-5" / "agent.wav"


async def test_stt_transcribe_agent_wav():
    if not AGENT_WAV.is_file():
        pytest.skip("live-trial-5 agent.wav not present")
    speech_v2 = pytest.importorskip("google.cloud.speech_v2")
    import google.auth
    from google.auth.exceptions import DefaultCredentialsError

    try:
        _credentials, project = google.auth.default()
    except DefaultCredentialsError:
        pytest.skip("no Application Default Credentials")
    if not project:
        pytest.skip("ADC present but no default project")

    client = speech_v2.SpeechAsyncClient()
    recognizer = f"projects/{project}/locations/global/recognizers/_"
    texts = await stt_transcribe_wav(AGENT_WAV, client=client, recognizer=recognizer)
    assert isinstance(texts, list)
    assert any(t.strip() for t in texts)
