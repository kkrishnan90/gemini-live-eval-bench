"""Gate over the real live-trial-5 bundle (fake judges; slicing on real logs)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from eval_gate import GATE_REPORT_FILENAME, run_gate
from gate_fixtures import FakeBFJudge, FakeUSFJudge

REPO_ROOT = Path(__file__).resolve().parents[3]
BUNDLE = REPO_ROOT / "artifacts" / "live-trial-5"

pytestmark = pytest.mark.skipif(not BUNDLE.exists(), reason="live-trial-5 bundle not present")


async def test_gate_on_live_trial_5(tmp_path, scenario):
    artifacts = tmp_path / "live-trial-5"
    shutil.copytree(BUNDLE, artifacts)
    bf, usf = FakeBFJudge(), FakeUSFJudge()
    report = await run_gate(artifacts, scenario, bf_judge=bf, usf_judge=usf)
    assert report.verdict == "score"  # end_reason=goal_resolved, clean judges
    # All three real user turns had intended text and audio segments.
    assert len(usf.calls[0]) == 3
    for _text, parts in usf.calls[0]:
        assert parts[0][1] == "audio/wav"
        assert len(parts[0][0]) > 44  # non-empty audio payload
    assert "QF7HK2" in bf.calls[0]["conversation_trace"]
    persisted = json.loads((artifacts / GATE_REPORT_FILENAME).read_text())
    assert persisted["verdict"] == "score"
