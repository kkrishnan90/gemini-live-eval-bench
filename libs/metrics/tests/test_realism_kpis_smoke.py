"""A1 smoke: realism_kpis.py main() on a synthetic artifact dir built here."""

import importlib.util
import json
import math
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[3]  # repo root (libs/metrics/tests/…)


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


realism_kpis = _load_script("realism_kpis")


def write_wav(
    path: Path,
    *,
    rate: int = 16000,
    tone_hz: float = 440.0,
    speech_ms: int = 300,
    silence_ms: int = 300,
    amp: int = 9000,
) -> None:
    """Tiny 16-bit mono WAV: a sine burst followed by silence."""
    n_speech = int(rate * speech_ms / 1000)
    n_silence = int(rate * silence_ms / 1000)
    t = np.arange(n_speech) / rate
    samples = np.concatenate([amp * np.sin(2 * np.pi * tone_hz * t), np.zeros(n_silence)])
    pcm = samples.astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


BUS_LINES = [
    '{"timestamp_ms": 0, "type": "agent_speech_start"}',
    '{"timestamp_ms": 400, "type": "agent_speech_end", "duration_ms": 400, "starved_ms": 0}',
    '{"timestamp_ms": 500, "type": "user_speech_start", "turn_index": 1}',
    '{"timestamp_ms": 500, "type": "user_speech", '
    '"text": "Um I want to check my booking.", "turn_index": 1}',
    '{"timestamp_ms": 1500, "type": "user_speech_end", "sent_ms": 1000, "turn_index": 1}',
    '{"timestamp_ms": 1600, "type": "agent_speech_start"}',
    '{"timestamp_ms": 2600, "type": "agent_speech_end", "duration_ms": 1000, "starved_ms": 0}',
]


def make_trial_dir(base: Path) -> Path:
    d = base / "trial-smoke"
    d.mkdir(parents=True)
    (d / "bus_events.jsonl").write_text("\n".join(BUS_LINES) + "\n", encoding="utf-8")
    (d / "audit_log.jsonl").write_text(
        '{"timestamp_ms": 0, "type": "setup_complete"}\n', encoding="utf-8"
    )
    # agent_heard.wav preferred over agent.wav for the loudness delta.
    write_wav(d / "user.wav", tone_hz=440.0)
    write_wav(d / "agent_heard.wav", tone_hz=330.0, amp=6000)
    return d


class TestRealismKpisMain:
    def test_json_mode_on_synthetic_fixture(self, tmp_path: Path, capsys):
        trial_dir = make_trial_dir(tmp_path)
        rc = realism_kpis.main([str(trial_dir), "--json"])
        assert rc == 0
        rows = json.loads(capsys.readouterr().out)
        assert len(rows) == 1
        k = rows[0]
        assert k["trial_id"] == "trial-smoke"

        # Transcript side: 7 words incl. one filler; spans 400+1000+1000 ms.
        assert k["words"] == 7
        assert math.isclose(k["speech_rate_wps"], 7 / 2.4, rel_tol=1e-6)
        assert math.isclose(k["filler_density_pct"], 100 / 7, rel_tol=1e-6)
        assert math.isclose(k["pause_ratio"], 200 / 2600, rel_tol=1e-6)
        assert k["overlap_pct"] == 0.0
        assert k["interruption_density_per_min"] == 0.0

        # Acoustic side: tone-vs-silence SNR and leg delta are finite.
        assert k["snr_db_user"] is not None and k["snr_db_user"] > 10.0
        assert isinstance(k["leg_loudness_delta_db"], float)

    def test_table_mode_prints_row(self, tmp_path: Path, capsys):
        trial_dir = make_trial_dir(tmp_path)
        assert realism_kpis.main([str(trial_dir)]) == 0
        out = capsys.readouterr().out
        assert "interr/min" in out  # header
        assert "trial-smoke" in out  # row

    def test_multiple_dirs_and_missing_wavs_degrade(self, tmp_path: Path, capsys):
        d1 = make_trial_dir(tmp_path / "a")
        d2 = tmp_path / "b" / "trial-bare"
        d2.mkdir(parents=True)
        (d2 / "bus_events.jsonl").write_text("\n".join(BUS_LINES) + "\n", encoding="utf-8")
        (d2 / "audit_log.jsonl").write_text(
            '{"timestamp_ms": 0, "type": "setup_complete"}\n', encoding="utf-8"
        )
        rc = realism_kpis.main([str(d1), str(d2), "--json"])
        assert rc == 0
        rows = json.loads(capsys.readouterr().out)
        assert [r["trial_id"] for r in rows] == ["trial-smoke", "trial-bare"]
        bare = rows[1]
        assert bare["snr_db_user"] is None  # no WAVs → honest nulls
        assert bare["leg_loudness_delta_db"] is None
        assert bare["words"] > 0  # transcript KPIs still computed
