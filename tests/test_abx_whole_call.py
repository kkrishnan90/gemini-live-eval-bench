"""TDD tests for Task 11: ABX whole-call mode + enforcing report + corpus KPIs.

Tests are written BEFORE implementation (RED phase). They cover:
- Whole-call pairing: class-matched pairs with seeded side assignment
- RMS normalisation: output WAVs within 0.5 dB of −23 dBFS after μ-law round-trip
- abx_report exit codes: 9/10 correct → exit 1; 5/10 → exit 0
- Wilson interval: two hand-computed reference cases (z=1.96)
- Invalid cue_tag warning (non-crashing)
- corpus_kpis: tiny synthetic stereo WAV → JSON with acoustic fields
"""

from __future__ import annotations

import csv
import json
import math
import random
import wave
from pathlib import Path

import numpy as np
import pytest

# ── helpers ──────────────────────────────────────────────────────────────────

TARGET_DBFS = -23.0
TARGET_RMS_INT16 = 32768.0 * 10.0 ** (TARGET_DBFS / 20.0)  # ≈ 2317.7


def _make_wav(
    path: Path,
    samples: np.ndarray,
    rate: int = 16000,
    channels: int = 1,
) -> None:
    """Write int16 PCM WAV."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        data = samples.astype(np.int16)
        if channels > 1 and data.ndim == 2:
            data = data.flatten(order="C")
        w.writeframes(data.tobytes())


def _make_wav_at_rms(
    path: Path,
    rms: float,
    duration_s: float = 0.5,
    rate: int = 16000,
) -> None:
    """Write mono WAV with a specified int16 RMS level."""
    n = int(duration_s * rate)
    rng = np.random.default_rng(7)
    x = rng.standard_normal(n)
    x = x / max(float(np.sqrt(np.mean(x**2))), 1e-12) * rms
    _make_wav(path, np.clip(np.rint(x), -32768, 32767))


def _make_silent_wav(path: Path, duration_s: float = 0.5, rate: int = 16000) -> None:
    """Write a near-silent WAV (tiny RMS so RMS-normalisation doesn't die on silence)."""
    n = int(duration_s * rate)
    rng = np.random.default_rng(13)
    # low amplitude so it doesn't dominate, but not pure silence
    x = (rng.standard_normal(n) * 100).astype(np.int16)
    _make_wav(path, x, rate)


def _read_wav_rms_int16(path: Path) -> float:
    """Return RMS of a WAV in int16 linear units."""
    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
        ch = w.getnchannels()
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)
    return float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0


# ── Wilson interval reference values (hand-computed, z=1.96) ─────────────────
#
# n=10, k=9  →  p̂=0.9
#   z²=3.8416, p̂(1−p̂)/n=0.009, z²/4n²=0.009604
#   margin_num = 1.96 × √(0.018604) = 1.96 × 0.136397 = 0.267338
#   denom      = 1 + 3.8416/10     = 1.38416
#   center_num = 0.9 + 0.19208     = 1.09208
#   center = 1.09208/1.38416 ≈ 0.78890
#   margin = 0.267338/1.38416 ≈ 0.19314
#   lo ≈ 0.5958, hi ≈ 0.9820
#
# n=10, k=5  →  p̂=0.5
#   margin_num = 1.96 × √(0.034604) = 1.96 × 0.18602 = 0.36459
#   center_num = 0.5 + 0.19208     = 0.69208
#   center = 0.69208/1.38416 = 0.5 (exact)
#   margin = 0.36459/1.38416 ≈ 0.26340
#   lo ≈ 0.2366, hi ≈ 0.7634

WILSON_CASES = [
    # (k, n, expected_lo, expected_hi, expected_p_hat)
    (9, 10, 0.5958, 0.9820, 0.9),
    (5, 10, 0.2366, 0.7634, 0.5),
]


# ── build a hand-crafted 10-row ABX sheet + key ───────────────────────────────


def _build_sheet_and_key(
    tmp_path: Path,
    n_correct: int,
    *,
    include_cue_tag: bool = False,
    bad_cue_tag: str | None = None,
) -> tuple[Path, Path]:
    """
    Build a 10-row study sheet + key CSV.
    truth_a = 'real' for all rows; listener picks 'a' for the first
    ``n_correct`` rows (correct) and 'b' for the remainder (wrong).
    """
    assert 0 <= n_correct <= 10
    rows_sheet = []
    rows_key = []
    for i in range(10):
        pair_id = f"pair-{i:03d}"
        listener_answer = "a" if i < n_correct else "b"  # b=wrong (real is a)
        row_s: dict[str, str] = {
            "pair_id": pair_id,
            "file_a": f"a_{i}.wav",
            "file_b": f"b_{i}.wav",
            "listener_answer": listener_answer,
        }
        if include_cue_tag or bad_cue_tag is not None:
            tag = bad_cue_tag if (bad_cue_tag and i == 0) else "timing"
            row_s["cue_tag"] = tag
            row_s["cue_note"] = ""
        rows_sheet.append(row_s)
        rows_key.append({"pair_id": pair_id, "truth_a": "real", "truth_b": "synthetic"})

    sheet_path = tmp_path / "sheet.csv"
    key_path = tmp_path / "sheet.key.csv"

    sheet_fields = list(rows_sheet[0])
    with sheet_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sheet_fields)
        writer.writeheader()
        writer.writerows(rows_sheet)

    with key_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["pair_id", "truth_a", "truth_b"])
        writer.writeheader()
        writer.writerows(rows_key)

    return sheet_path, key_path


# ═════════════════════════════════════════════════════════════════════════════
# TESTS
# ═════════════════════════════════════════════════════════════════════════════


class TestWholCallPairing:
    """Whole-call pairs are class-matched and sides are seeded-random."""

    def test_pairing_class_matched(self, tmp_path: Path) -> None:
        """Each pair shares the same scenario_class prefix."""
        real_dir = tmp_path / "real"
        synth_dir = tmp_path / "synth"
        real_dir.mkdir()
        synth_dir.mkdir()

        # Two classes, two files per class per side
        for name in ["scA__001.wav", "scA__002.wav", "scB__001.wav"]:
            _make_silent_wav(real_dir / name)
            _make_silent_wav(synth_dir / name)

        out_dir = tmp_path / "out"
        out_dir.mkdir()

        from scripts.abx_study import build_whole_call_pairs

        pairs = build_whole_call_pairs(
            sorted((real_dir).glob("*.wav")),
            sorted((synth_dir).glob("*.wav")),
            rng=random.Random(0),
            out_dir=out_dir,
        )

        assert len(pairs) == 3, f"expected 3 pairs, got {len(pairs)}"
        for p in pairs:
            assert p["scenario_class"] in {"scA", "scB"}, (
                f"unexpected class {p['scenario_class']!r}"
            )
        # Both sides of each pair come from the same class
        class_counts = {}
        for p in pairs:
            class_counts[p["scenario_class"]] = class_counts.get(p["scenario_class"], 0) + 1
        assert class_counts.get("scA", 0) == 2
        assert class_counts.get("scB", 0) == 1

    def test_side_assignment_seeded(self, tmp_path: Path) -> None:
        """Same seed → same side assignment (real-first / synth-first)."""
        real_dir = tmp_path / "real"
        synth_dir = tmp_path / "synth"
        real_dir.mkdir()
        synth_dir.mkdir()

        for name in ["cls__001.wav", "cls__002.wav"]:
            _make_silent_wav(real_dir / name)
            _make_silent_wav(synth_dir / name)

        out_dir1 = tmp_path / "out1"
        out_dir2 = tmp_path / "out2"
        out_dir1.mkdir()
        out_dir2.mkdir()

        from scripts.abx_study import build_whole_call_pairs

        pairs1 = build_whole_call_pairs(
            sorted(real_dir.glob("*.wav")),
            sorted(synth_dir.glob("*.wav")),
            rng=random.Random(42),
            out_dir=out_dir1,
        )
        pairs2 = build_whole_call_pairs(
            sorted(real_dir.glob("*.wav")),
            sorted(synth_dir.glob("*.wav")),
            rng=random.Random(42),
            out_dir=out_dir2,
        )

        truths1 = [(p["truth_a"], p["truth_b"]) for p in pairs1]
        truths2 = [(p["truth_a"], p["truth_b"]) for p in pairs2]
        assert truths1 == truths2, "same seed must produce same side assignment"

    def test_cue_columns_present(self, tmp_path: Path) -> None:
        """Sheet rows include cue_tag and cue_note columns."""
        real_dir = tmp_path / "real"
        synth_dir = tmp_path / "synth"
        real_dir.mkdir()
        synth_dir.mkdir()

        _make_silent_wav(real_dir / "x__001.wav")
        _make_silent_wav(synth_dir / "x__001.wav")

        out_dir = tmp_path / "out"
        out_dir.mkdir()

        from scripts.abx_study import build_whole_call_pairs

        pairs = build_whole_call_pairs(
            sorted(real_dir.glob("*.wav")),
            sorted(synth_dir.glob("*.wav")),
            rng=random.Random(0),
            out_dir=out_dir,
        )
        assert len(pairs) == 1
        assert "cue_tag" in pairs[0], "cue_tag column missing"
        assert "cue_note" in pairs[0], "cue_note column missing"

    def test_cue_tags_constant_exported(self) -> None:
        """CUE_TAGS is a module-level tuple with exactly the specified values."""
        from scripts.abx_study import CUE_TAGS

        expected = (
            "timing",
            "voice-identity",
            "disfluency",
            "scene",
            "channel",
            "reactions",
            "content",
            "other",
        )
        assert CUE_TAGS == expected, f"CUE_TAGS mismatch: {CUE_TAGS!r}"

    def test_unmatched_class_files_excluded(self, tmp_path: Path) -> None:
        """Files without a matching class on the other side are skipped."""
        real_dir = tmp_path / "real"
        synth_dir = tmp_path / "synth"
        real_dir.mkdir()
        synth_dir.mkdir()

        _make_silent_wav(real_dir / "alpha__001.wav")  # no matching synth class
        _make_silent_wav(synth_dir / "beta__001.wav")  # no matching real class
        _make_silent_wav(real_dir / "gamma__001.wav")
        _make_silent_wav(synth_dir / "gamma__001.wav")

        out_dir = tmp_path / "out"
        out_dir.mkdir()

        from scripts.abx_study import build_whole_call_pairs

        pairs = build_whole_call_pairs(
            sorted(real_dir.glob("*.wav")),
            sorted(synth_dir.glob("*.wav")),
            rng=random.Random(0),
            out_dir=out_dir,
        )
        assert len(pairs) == 1
        assert pairs[0]["scenario_class"] == "gamma"


class TestNormalisationAndMuLaw:
    """Output WAVs are RMS-normalised to −23 dBFS (within 0.5 dB)."""

    def test_normalisation_within_half_db(self, tmp_path: Path) -> None:
        """File normalised from −10 dBFS lands within 0.5 dB of −23 dBFS."""
        src = tmp_path / "src.wav"
        dst = tmp_path / "dst.wav"

        # Write WAV at about −10 dBFS (RMS ≈ 10355)
        rms_10dbfs = 32768.0 * 10.0 ** (-10.0 / 20.0)
        _make_wav_at_rms(src, rms_10dbfs, duration_s=1.0)

        from scripts.abx_study import normalise_and_mlaw_roundtrip

        normalise_and_mlaw_roundtrip(src, dst)

        assert dst.exists(), "output WAV not created"
        out_rms = _read_wav_rms_int16(dst)
        out_dbfs = 20.0 * math.log10(max(out_rms, 1e-9) / 32768.0)
        assert abs(out_dbfs - TARGET_DBFS) <= 0.5, (
            f"output {out_dbfs:.2f} dBFS not within 0.5 dB of {TARGET_DBFS} dBFS"
        )

    def test_both_files_of_pair_normalised(self, tmp_path: Path) -> None:
        """Both A and B files written by build_whole_call_pairs are normalised."""
        real_dir = tmp_path / "real"
        synth_dir = tmp_path / "synth"
        real_dir.mkdir()
        synth_dir.mkdir()

        rms_high = 32768.0 * 10.0 ** (-5.0 / 20.0)
        rms_low = 32768.0 * 10.0 ** (-30.0 / 20.0)
        _make_wav_at_rms(real_dir / "cls__001.wav", rms_high, duration_s=0.5)
        _make_wav_at_rms(synth_dir / "cls__001.wav", rms_low, duration_s=0.5)

        out_dir = tmp_path / "out"
        out_dir.mkdir()

        from scripts.abx_study import build_whole_call_pairs

        pairs = build_whole_call_pairs(
            sorted(real_dir.glob("*.wav")),
            sorted(synth_dir.glob("*.wav")),
            rng=random.Random(0),
            out_dir=out_dir,
        )
        assert len(pairs) == 1
        for side in ("file_a", "file_b"):
            p = Path(pairs[0][side])
            rms = _read_wav_rms_int16(p)
            dbfs = 20.0 * math.log10(max(rms, 1e-9) / 32768.0)
            assert abs(dbfs - TARGET_DBFS) <= 0.5, (
                f"{side} → {p.name}: {dbfs:.2f} dBFS not within 0.5 dB of {TARGET_DBFS}"
            )


# ── Wilson interval ───────────────────────────────────────────────────────────


class TestWilsonInterval:
    """Wilson interval formula matches hand-computed reference values."""

    @pytest.mark.parametrize("k,n,exp_lo,exp_hi,exp_p_hat", WILSON_CASES)
    def test_wilson_reference_cases(
        self,
        k: int,
        n: int,
        exp_lo: float,
        exp_hi: float,
        exp_p_hat: float,
    ) -> None:
        from scripts.abx_report import wilson_interval

        lo, p_hat, hi = wilson_interval(k, n)
        assert abs(p_hat - exp_p_hat) < 1e-9, f"p_hat {p_hat} != {exp_p_hat}"
        assert abs(lo - exp_lo) < 1e-3, f"lo {lo:.4f} != {exp_lo:.4f}"
        assert abs(hi - exp_hi) < 1e-3, f"hi {hi:.4f} != {exp_hi:.4f}"

    def test_wilson_zero_n(self) -> None:
        from scripts.abx_report import wilson_interval

        lo, p_hat, hi = wilson_interval(0, 0)
        assert 0.0 <= lo <= hi <= 1.0

    def test_wilson_all_correct(self) -> None:
        from scripts.abx_report import wilson_interval

        lo, p_hat, hi = wilson_interval(10, 10)
        assert p_hat == 1.0
        assert lo > 0.6  # should be high
        assert hi == 1.0 or hi <= 1.0


# ── abx_report exit codes ─────────────────────────────────────────────────────


class TestAbxReportExitCodes:
    """Gate enforcement: exit 1 above --max-rate, exit 0 at-or-below."""

    def _run_report(
        self,
        tmp_path: Path,
        n_correct: int,
        max_rate: float = 0.65,
        include_cue_tag: bool = False,
        bad_cue_tag: str | None = None,
        extra_args: list[str] | None = None,
    ) -> int:
        sheet, key = _build_sheet_and_key(
            tmp_path,
            n_correct,
            include_cue_tag=include_cue_tag,
            bad_cue_tag=bad_cue_tag,
        )
        from scripts.abx_report import main

        argv = [str(sheet), str(key), f"--max-rate={max_rate}"]
        if extra_args:
            argv.extend(extra_args)
        return main(argv)

    def test_9_of_10_correct_exits_1(self, tmp_path: Path) -> None:
        """9/10 → discrimination 0.9 > 0.65 → exit 1."""
        code = self._run_report(tmp_path, n_correct=9)
        assert code == 1, f"expected exit 1, got {code}"

    def test_5_of_10_correct_exits_0(self, tmp_path: Path) -> None:
        """5/10 → discrimination 0.5 ≤ 0.65 → exit 0."""
        code = self._run_report(tmp_path, n_correct=5)
        assert code == 0, f"expected exit 0, got {code}"

    def test_exactly_at_threshold_exits_0(self, tmp_path: Path) -> None:
        """Rate exactly equal to --max-rate → exit 0 (at-or-below)."""
        # 13/20 = 0.65 exactly; but we have only 10 rows in _build_sheet_and_key,
        # so use a custom rate threshold instead: max-rate=0.5, 5/10 correct → at-or-below
        subdir = tmp_path / "a"
        subdir.mkdir()
        code = self._run_report(subdir, n_correct=5, max_rate=0.5)
        assert code == 0, f"expected exit 0 at threshold, got {code}"


class TestCueTagValidation:
    """Invalid cue_tag values emit a warning line but do not crash."""

    def test_invalid_tag_warns_not_crashes(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        sheet, key = _build_sheet_and_key(
            tmp_path,
            n_correct=5,
            bad_cue_tag="not-a-valid-tag",
        )
        from scripts.abx_report import main

        code = main([str(sheet), str(key)])
        out, err = capsys.readouterr()
        combined = (out + err).lower()
        assert "warning" in combined or "invalid" in combined, (
            f"expected a warning about invalid tag; got stdout={out!r} stderr={err!r}"
        )
        # Should not crash — any reasonable exit code is ok (0 or 1 based on rate)
        assert isinstance(code, int)

    def test_valid_tags_no_warning(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        sheet, key = _build_sheet_and_key(
            tmp_path,
            n_correct=5,
            include_cue_tag=True,  # uses "timing" which is valid
        )
        from scripts.abx_report import main

        main([str(sheet), str(key)])
        _, err = capsys.readouterr()
        assert "invalid" not in err.lower(), f"unexpected invalid-tag warning: {err!r}"


# ── corpus_kpis ───────────────────────────────────────────────────────────────


class TestCorpusKpis:
    """corpus_kpis processes dual-channel WAVs and emits JSON with acoustic KPIs."""

    def _make_stereo_wav(self, path: Path, duration_s: float = 1.0, rate: int = 8000) -> None:
        """Write a 2-channel WAV (user=ch0, agent=ch1) with bimodal energy pattern.

        The user channel alternates loud (speech-like) and quiet (silence-like)
        segments so that ``estimate_snr_db`` can distinguish the two populations
        and return a non-null value.
        """
        n = int(duration_s * rate)
        rng = np.random.default_rng(99)

        # User: alternate speech-level and silence-level frames (100 ms each)
        frame = max(1, rate // 10)
        user = np.zeros(n, dtype=np.float64)
        for i in range(n // frame):
            seg = rng.standard_normal(frame)
            if i % 2 == 0:
                seg *= 32768.0 * 10.0 ** (-15.0 / 20.0)  # speech: −15 dBFS
            else:
                seg *= 32768.0 * 10.0 ** (-40.0 / 20.0)  # silence: −40 dBFS
            user[i * frame : (i + 1) * frame] = seg

        # Agent: uniform noise at −20 dBFS (loudness delta test only)
        agent = rng.standard_normal(n) * (32768.0 * 10.0 ** (-20.0 / 20.0))

        interleaved = np.empty(2 * n, dtype=np.int16)
        interleaved[0::2] = np.clip(np.rint(user), -32768, 32767).astype(np.int16)
        interleaved[1::2] = np.clip(np.rint(agent), -32768, 32767).astype(np.int16)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(interleaved.tobytes())

    def test_corpus_kpis_json_output(self, tmp_path: Path) -> None:
        """corpus_kpis emits JSON with aggregate kpis and proposed_patch keys."""
        corpus_dir = tmp_path / "corpus"
        corpus_dir.mkdir()
        self._make_stereo_wav(corpus_dir / "scA__001.wav")
        self._make_stereo_wav(corpus_dir / "scA__002.wav")

        out_json = tmp_path / "kpis.json"
        from scripts.corpus_kpis import main

        code = main([str(corpus_dir), "--json", str(out_json)])
        assert code == 0, f"expected exit 0, got {code}"
        assert out_json.exists()
        payload = json.loads(out_json.read_text())
        assert "aggregate_kpis" in payload, f"missing 'aggregate_kpis' in {list(payload)}"
        assert "proposed_patch" in payload, f"missing 'proposed_patch' in {list(payload)}"

    def test_corpus_kpis_acoustic_fields_present(self, tmp_path: Path) -> None:
        """Acoustic KPIs (leg_loudness_delta_db, snr_db_user) are non-null."""
        corpus_dir = tmp_path / "corpus"
        corpus_dir.mkdir()
        self._make_stereo_wav(corpus_dir / "x__001.wav", duration_s=2.0)

        out_json = tmp_path / "kpis.json"
        from scripts.corpus_kpis import main

        main([str(corpus_dir), "--json", str(out_json)])
        payload = json.loads(out_json.read_text())
        agg = payload["aggregate_kpis"]
        assert agg.get("leg_loudness_delta_db") is not None, (
            "leg_loudness_delta_db should be non-null"
        )
        assert agg.get("snr_db_user") is not None, "snr_db_user should be non-null"

    def test_corpus_kpis_bus_kpis_null(self, tmp_path: Path) -> None:
        """KPIs needing bus events are null (no events available for raw WAVs)."""
        corpus_dir = tmp_path / "corpus"
        corpus_dir.mkdir()
        self._make_stereo_wav(corpus_dir / "y__001.wav")

        out_json = tmp_path / "kpis.json"
        from scripts.corpus_kpis import main

        main([str(corpus_dir), "--json", str(out_json)])
        payload = json.loads(out_json.read_text())
        agg = payload["aggregate_kpis"]
        for null_field in ("pause_ratio", "filler_density_pct", "gap_median_ms"):
            assert agg.get(null_field) is None, (
                f"{null_field} should be null without bus events, got {agg.get(null_field)}"
            )

    def test_corpus_kpis_empty_dir(self, tmp_path: Path) -> None:
        """Empty corpus directory → non-zero exit code and no crash."""
        corpus_dir = tmp_path / "empty"
        corpus_dir.mkdir()
        out_json = tmp_path / "kpis.json"
        from scripts.corpus_kpis import main

        code = main([str(corpus_dir), "--json", str(out_json)])
        assert code != 0, "expected non-zero exit for empty corpus"
