"""Tests for realism_kpis.py --gate flag and timing histogram extraction (Task 8).

TDD: written before implementation.

Bundle design:
- bundle_a: alternating user/agent turns with 250 ms gaps (pause_ratio ≈ 0.17,
  within the realism band 0.10–0.45) — used for histogram shape and exit-0 tests.
- bundle_b: same structure but with 8 s gaps (pause_ratio ≈ 0.87, far outside band)
  — used for the exit-1 / fail-verdict tests.

Exit-code-0 design: without WAVs, leg_loudness_delta_db is None → 'fail' under the
full realism suite.  Rather than creating synthetic WAV files, we add the documented
``--metrics`` subset flag and gate only on ``pause_ratio`` for the exit-0 assertion.
This is transparent: evaluate() is never weakened; --metrics merely narrows which
aggregate verdicts trigger exit 1.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Bundle fixture helpers
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")


def _make_bundle(tmp_path: Path, name: str, gap_ms: float, n_turns: int = 3) -> Path:
    """Minimal artifact bundle — alternating user/agent turns, no WAVs.

    Each turn: user speaks 1 000 ms, silence of *gap_ms*, agent speaks 1 000 ms,
    silence of *gap_ms*, repeat.

    With n_turns=3 and gap_ms=250 the final agent_speech_end lands at 7 250 ms:
        duration_ms = 7 250; speech_ms = 6 000; pause_ratio ≈ 0.172 (PASS).
    With n_turns=3 and gap_ms=8 000 the final agent_speech_end lands at 46 000 ms:
        duration_ms = 46 000; speech_ms = 6 000; pause_ratio ≈ 0.870 (FAIL).
    """
    bundle = tmp_path / name
    bundle.mkdir()

    events: list[dict] = []
    t = 0.0
    for _ in range(n_turns):
        events.append({"timestamp_ms": t, "type": "user_speech_start"})
        t += 1000.0
        events.append({"timestamp_ms": t, "type": "user_speech_end"})
        t += gap_ms
        events.append({"timestamp_ms": t, "type": "agent_speech_start"})
        t += 1000.0
        events.append({"timestamp_ms": t, "type": "agent_speech_end"})
        t += gap_ms

    _write_jsonl(bundle / "bus_events.jsonl", events)
    _write_jsonl(bundle / "audit_log.jsonl", [])  # empty — no acoustic or audit KPIs
    return bundle


@pytest.fixture
def bundle_a(tmp_path: Path) -> Path:
    """250 ms gaps → pause_ratio ≈ 0.17 (within realism band)."""
    return _make_bundle(tmp_path, "bundle_a", gap_ms=250.0, n_turns=3)


@pytest.fixture
def bundle_b(tmp_path: Path) -> Path:
    """8 000 ms gaps → pause_ratio ≈ 0.87 (far outside realism band)."""
    return _make_bundle(tmp_path, "bundle_b", gap_ms=8000.0, n_turns=3)


# ---------------------------------------------------------------------------
# (a) Histogram extraction counts
# ---------------------------------------------------------------------------


def test_histogram_gap_count_bundle_a(bundle_a: Path) -> None:
    """With 3 turns there are exactly 5 cross-leg gap measurements.

    Span sequence (user→agent→user→agent→user→agent):
      user_end→agent_start ×3, agent_end→user_start ×2 = 5 gaps.
    The final agent span has no subsequent user span, so no 6th gap is emitted.
    """
    from eval_metrics import load_bus_events

    from scripts.realism_kpis import compute_histograms

    bus = load_bus_events(bundle_a / "bus_events.jsonl")
    hists = compute_histograms(bus)
    assert sum(hists["gap_ms"]["counts"]) == 5


def test_histogram_gap_count_bundle_b(bundle_b: Path) -> None:
    """Bundle B also produces exactly 5 cross-leg gaps."""
    from eval_metrics import load_bus_events

    from scripts.realism_kpis import compute_histograms

    bus = load_bus_events(bundle_b / "bus_events.jsonl")
    hists = compute_histograms(bus)
    assert sum(hists["gap_ms"]["counts"]) == 5


def test_histogram_structure_keys(bundle_a: Path) -> None:
    """compute_histograms returns gap_ms, overlap_ms, ipu_ms with bin_edges+counts."""
    from eval_metrics import load_bus_events

    from scripts.realism_kpis import compute_histograms

    bus = load_bus_events(bundle_a / "bus_events.jsonl")
    hists = compute_histograms(bus)
    for key in ("gap_ms", "overlap_ms", "ipu_ms"):
        assert key in hists, f"missing key {key!r}"
        h = hists[key]
        assert "bin_edges" in h and "counts" in h
        # Either both empty or len(edges) == len(counts) + 1
        if h["bin_edges"] or h["counts"]:
            assert len(h["bin_edges"]) == len(h["counts"]) + 1


def test_histogram_gap_values_bundle_a(bundle_a: Path) -> None:
    """All five gaps in bundle A are exactly 250 ms."""
    from eval_metrics import load_bus_events

    from scripts.realism_kpis import _extract_timing_values

    bus = load_bus_events(bundle_a / "bus_events.jsonl")
    vals = _extract_timing_values(bus)
    assert len(vals["gap_ms"]) == 5
    assert all(abs(g - 250.0) < 0.5 for g in vals["gap_ms"])


def test_histogram_gap_values_bundle_b(bundle_b: Path) -> None:
    """All five gaps in bundle B are exactly 8 000 ms."""
    from eval_metrics import load_bus_events

    from scripts.realism_kpis import _extract_timing_values

    bus = load_bus_events(bundle_b / "bus_events.jsonl")
    vals = _extract_timing_values(bus)
    assert len(vals["gap_ms"]) == 5
    assert all(abs(g - 8000.0) < 0.5 for g in vals["gap_ms"])


def test_histogram_no_overlaps_in_sequential_speech(bundle_a: Path) -> None:
    """Sequential (non-overlapping) speech yields an empty overlap_ms histogram."""
    from eval_metrics import load_bus_events

    from scripts.realism_kpis import _extract_timing_values

    bus = load_bus_events(bundle_a / "bus_events.jsonl")
    vals = _extract_timing_values(bus)
    assert vals["overlap_ms"] == []


def test_histogram_ipu_count_bundle_a(bundle_a: Path) -> None:
    """Bundle A: 3 user spans + 3 agent spans separated by >180 ms = 6 IPUs."""
    from eval_metrics import load_bus_events

    from scripts.realism_kpis import _extract_timing_values

    bus = load_bus_events(bundle_a / "bus_events.jsonl")
    vals = _extract_timing_values(bus)
    assert len(vals["ipu_ms"]) == 6
    assert all(abs(d - 1000.0) < 0.5 for d in vals["ipu_ms"])


# ---------------------------------------------------------------------------
# (b) gap_median_ms KPI values
# ---------------------------------------------------------------------------


def test_gap_median_ms_bundle_a(bundle_a: Path) -> None:
    """Bundle A gap_median_ms ≈ 250 ms."""
    from scripts.realism_kpis import trial_kpis

    kpis = trial_kpis(bundle_a)
    assert "gap_median_ms" in kpis
    assert kpis["gap_median_ms"] is not None
    assert abs(kpis["gap_median_ms"] - 250.0) < 1.0


def test_gap_median_ms_bundle_b(bundle_b: Path) -> None:
    """Bundle B gap_median_ms ≈ 8 000 ms."""
    from scripts.realism_kpis import trial_kpis

    kpis = trial_kpis(bundle_b)
    assert kpis["gap_median_ms"] is not None
    assert abs(kpis["gap_median_ms"] - 8000.0) < 1.0


def test_gap_median_ms_null_when_no_speech(tmp_path: Path) -> None:
    """Bundle with no speech events → gap_median_ms is None."""
    bundle = tmp_path / "nospeech"
    bundle.mkdir()
    _write_jsonl(bundle / "bus_events.jsonl", [{"timestamp_ms": 0.0, "type": "setup_complete"}])
    _write_jsonl(bundle / "audit_log.jsonl", [])

    from scripts.realism_kpis import trial_kpis

    kpis = trial_kpis(bundle)
    assert kpis["gap_median_ms"] is None


# ---------------------------------------------------------------------------
# (c) --gate verdict tests: bundle B fails; gap_median_ms always n/a
# ---------------------------------------------------------------------------


def test_gate_realism_bundle_b_fails_pause_ratio(bundle_b: Path) -> None:
    """Bundle B pause_ratio ≈ 0.87 — outside 0.10–0.45 band → verdict 'fail'."""
    from eval_metrics import evaluate

    from scripts.realism_kpis import trial_kpis

    kpis = trial_kpis(bundle_b)
    verdicts = evaluate(kpis, "realism")
    assert verdicts["pause_ratio"] == "fail", f"expected fail, got {verdicts['pause_ratio']!r}"


def test_gate_gap_median_ms_always_na(bundle_b: Path) -> None:
    """gap_median_ms is a reserved band → verdict is always 'n/a' regardless of value."""
    from eval_metrics import evaluate

    from scripts.realism_kpis import trial_kpis

    kpis = trial_kpis(bundle_b)
    assert kpis["gap_median_ms"] is not None  # field is computed (8000 ms)
    verdicts = evaluate(kpis, "realism")
    assert verdicts["gap_median_ms"] == "n/a"


# ---------------------------------------------------------------------------
# (d) Exit-code tests via subprocess
# ---------------------------------------------------------------------------


def test_exit_code_zero_with_pause_ratio_subset(bundle_a: Path) -> None:
    """--gate realism --metrics pause_ratio exits 0 when bundle A pause_ratio passes.

    Design rationale: without WAVs, leg_loudness_delta_db is None → 'fail' under the
    full realism suite.  The --metrics flag narrows which metrics trigger exit 1 without
    weakening evaluate() — all bands are still evaluated, only the exit-code gate uses
    the subset.  Bundle A pause_ratio ≈ 0.172 is inside the 0.10–0.45 band → PASS.
    """
    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle_a),
            "--gate",
            "realism",
            "--metrics",
            "pause_ratio",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_exit_code_one_on_bundle_b_pause_ratio(bundle_b: Path) -> None:
    """--gate realism --metrics pause_ratio exits 1 when bundle B pause_ratio fails."""
    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle_b),
            "--gate",
            "realism",
            "--metrics",
            "pause_ratio",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert result.returncode == 1, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_json_gate_output_structure_and_gap_verdict(bundle_b: Path) -> None:
    """--json --gate output contains verdicts/suite/histograms; gap_median_ms is 'n/a'.

    With --metrics pause_ratio,gap_median_ms the FULL suite verdicts must still appear
    in 'verdicts' (including leg_loudness_delta_db); only the exit-code gate is narrowed.
    """
    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle_b),
            "--gate",
            "realism",
            "--metrics",
            "pause_ratio,gap_median_ms",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert result.returncode == 1  # pause_ratio fails
    data = json.loads(result.stdout)
    assert "verdicts" in data, "missing 'verdicts' key"
    assert "suite" in data, "missing 'suite' key"
    assert "histograms" in data, "missing 'histograms' key"
    assert data["suite"] == "realism"
    assert data["verdicts"]["gap_median_ms"] == "n/a"
    assert data["verdicts"]["pause_ratio"] == "fail"
    # Full suite verdicts must be present even though --metrics narrowed the exit-code gate
    assert "leg_loudness_delta_db" in data["verdicts"], (
        "full suite verdict missing: leg_loudness_delta_db not in verdicts"
    )
    for hist_key in ("gap_ms", "overlap_ms", "ipu_ms"):
        assert hist_key in data["histograms"], f"missing histogram key {hist_key!r}"


def test_metrics_subset_full_verdicts_in_json(bundle_a: Path) -> None:
    """--metrics pause_ratio: JSON verdicts still contain all realism-suite metrics.

    The subset flag narrows exit-code decisions, not the verdict report.
    """
    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle_a),
            "--gate",
            "realism",
            "--metrics",
            "pause_ratio",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert result.returncode == 0  # only pause_ratio gates exit-code; it passes for bundle A
    data = json.loads(result.stdout)
    # All realism suite metrics must be in verdicts
    for metric in ("pause_ratio", "leg_loudness_delta_db", "gap_median_ms", "speech_rate_wps"):
        assert metric in data["verdicts"], f"metric {metric!r} missing from verdicts"


def test_metrics_subset_disclosure_in_json(bundle_a: Path) -> None:
    """When --metrics is active, JSON output includes 'gated_metrics' disclosure field."""
    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle_a),
            "--gate",
            "realism",
            "--metrics",
            "pause_ratio",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    data = json.loads(result.stdout)
    assert "gated_metrics" in data, "missing 'gated_metrics' disclosure field"
    assert "pause_ratio" in data["gated_metrics"]


def test_metrics_subset_disclosure_in_stdout(bundle_a: Path) -> None:
    """When --metrics is active, plain-text header discloses the narrowing."""
    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle_a),
            "--gate",
            "realism",
            "--metrics",
            "pause_ratio",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    # Header must mention the subset so operators know exit-code is narrowed
    assert "exit-code gate limited to" in result.stdout, (
        f"disclosure phrase missing from stdout:\n{result.stdout}"
    )
    assert "pause_ratio" in result.stdout


def test_metrics_subset_full_verdicts_in_stdout(bundle_a: Path) -> None:
    """--metrics pause_ratio: plain-text verdict table still shows leg_loudness_delta_db row."""
    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle_a),
            "--gate",
            "realism",
            "--metrics",
            "pause_ratio",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert "leg_loudness_delta_db" in result.stdout, (
        f"leg_loudness_delta_db missing from verdict table:\n{result.stdout}"
    )


def test_backward_compat_no_gate_exits_zero(bundle_a: Path) -> None:
    """Without --gate the script exits 0 (backward compatible)."""
    result = subprocess.run(
        [sys.executable, "scripts/realism_kpis.py", str(bundle_a)],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert result.returncode == 0, f"stderr:\n{result.stderr}"


def test_argparse_error_exits_two() -> None:
    """Unknown CLI flag → argparse exits 2 (disambiguated from gate-fail exit 1)."""
    result = subprocess.run(
        [sys.executable, "scripts/realism_kpis.py", "--unknown-flag"],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert result.returncode == 2


# ---------------------------------------------------------------------------
# (e) --baseline-allow legacy tests (Task 9)
# ---------------------------------------------------------------------------

import struct  # noqa: E402 — needed only in this section
import wave as _wave  # noqa: E402


def _write_wav(path: Path, amplitude: float, n_samples: int = 8000, rate: int = 8000) -> None:
    """Write a mono 16-bit WAV with constant amplitude in [-1, 1]."""
    sample = int(max(-32768, min(32767, amplitude * 32767)))
    with _wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{n_samples}h", *([sample] * n_samples)))


def _make_legacy_bundle_no_wavs(tmp_path: Path, name: str) -> Path:
    """Legacy bundle: no WAVs, manifest without format_version, minimal events."""
    bundle = tmp_path / name
    bundle.mkdir()
    # Manifest without format_version (legacy)
    (bundle / "manifest.json").write_text(json.dumps({"channels": {}}), encoding="utf-8")
    # Minimal bus events so the bundle loads without error
    events: list[dict] = []
    t = 0.0
    for _ in range(2):
        events.append({"timestamp_ms": t, "type": "user_speech_start"})
        t += 1000.0
        events.append({"timestamp_ms": t, "type": "user_speech_end"})
        t += 300.0
        events.append({"timestamp_ms": t, "type": "agent_speech_start"})
        t += 1000.0
        events.append({"timestamp_ms": t, "type": "agent_speech_end"})
        t += 300.0
    _write_jsonl(bundle / "bus_events.jsonl", events)
    _write_jsonl(bundle / "audit_log.jsonl", [])
    return bundle


def _make_legacy_bundle_loud_user(tmp_path: Path, name: str) -> Path:
    """Legacy bundle: loud user.wav + near-silent agent.wav → leg_loudness_delta_db >> 6 dB.

    user RMS ≈ 0 dBFS, agent RMS ≈ −90 dBFS → delta ≈ +90 dB → outside [−6, 6] → 'fail'.
    Manifest has no format_version (legacy bundle).
    """
    bundle = tmp_path / name
    bundle.mkdir()
    (bundle / "manifest.json").write_text(json.dumps({"channels": {}}), encoding="utf-8")
    events: list[dict] = []
    t = 0.0
    for _ in range(2):
        events.append({"timestamp_ms": t, "type": "user_speech_start"})
        t += 1000.0
        events.append({"timestamp_ms": t, "type": "user_speech_end"})
        t += 300.0
        events.append({"timestamp_ms": t, "type": "agent_speech_start"})
        t += 1000.0
        events.append({"timestamp_ms": t, "type": "agent_speech_end"})
        t += 300.0
    _write_jsonl(bundle / "bus_events.jsonl", events)
    _write_jsonl(bundle / "audit_log.jsonl", [])
    # user.wav: loud (≈ 0 dBFS)
    _write_wav(bundle / "user.wav", amplitude=0.99)
    # agent.wav: near-silent (amplitude = 1/32767 ≈ −90 dBFS)
    _write_wav(bundle / "agent.wav", amplitude=1.0 / 32767)
    return bundle


def _make_v2_bundle_no_wavs(tmp_path: Path, name: str) -> Path:
    """v2 bundle (format_version=2): no WAVs → leg_loudness_delta_db is None."""
    bundle = tmp_path / name
    bundle.mkdir()
    (bundle / "manifest.json").write_text(
        json.dumps({"format_version": 2, "channels": {}}), encoding="utf-8"
    )
    events: list[dict] = []
    t = 0.0
    for _ in range(2):
        events.append({"timestamp_ms": t, "type": "user_speech_start"})
        t += 1000.0
        events.append({"timestamp_ms": t, "type": "user_speech_end"})
        t += 300.0
        events.append({"timestamp_ms": t, "type": "agent_speech_start"})
        t += 1000.0
        events.append({"timestamp_ms": t, "type": "agent_speech_end"})
        t += 300.0
    _write_jsonl(bundle / "bus_events.jsonl", events)
    _write_jsonl(bundle / "audit_log.jsonl", [])
    return bundle


def test_legacy_skip_none_acoustic_legacy_bundle(tmp_path: Path) -> None:
    """Legacy bundle with no WAVs → leg_loudness_delta_db None → 'legacy-skip', not 'fail'.

    Without WAVs, leg_loudness_delta_db is None.  Under --baseline-allow legacy the bundle
    has no format_version, so the missing-evidence downgrade applies.

    Design: --metrics leg_loudness_delta_db scopes the exit-code gate to the acoustic metric
    only (the synthetic bundle has no text → speech_rate_wps fails, but we are testing the
    acoustic downgrade, not speech-rate compliance).  The full verdicts still include all
    scored-suite metrics, so the table shows the speech_rate_wps 'fail' — nothing is hidden.
    """
    bundle = _make_legacy_bundle_no_wavs(tmp_path, "legacy_no_wavs")
    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle),
            "--gate",
            "scored",
            "--baseline-allow",
            "legacy",
            "--metrics",
            "leg_loudness_delta_db",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    data = json.loads(result.stdout)
    assert data["verdicts"]["leg_loudness_delta_db"] == "legacy-skip", (
        f"expected legacy-skip, got {data['verdicts']['leg_loudness_delta_db']!r}\n"
        f"full verdicts: {data['verdicts']}"
    )


def test_legacy_skip_nonnone_outofband_remains_fail(tmp_path: Path) -> None:
    """Legacy bundle with non-None out-of-band leg_loudness_delta_db → 'fail', not 'legacy-skip'.

    The honesty rule: 'legacy-skip' only applies when evidence is missing (None).
    A real out-of-band value on a legacy bundle still fails.

    Design: --metrics leg_loudness_delta_db scopes exit-code to the acoustic metric so that
    the exit-1 assertion is unambiguously caused by the out-of-band acoustic value.
    """
    bundle = _make_legacy_bundle_loud_user(tmp_path, "legacy_loud_user")
    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle),
            "--gate",
            "scored",
            "--baseline-allow",
            "legacy",
            "--metrics",
            "leg_loudness_delta_db",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    # exit 1 because leg_loudness_delta_db is out-of-band and value is not None
    assert result.returncode == 1, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    data = json.loads(result.stdout)
    assert data["verdicts"]["leg_loudness_delta_db"] == "fail", (
        f"expected fail, got {data['verdicts']['leg_loudness_delta_db']!r}"
    )


def test_aggregate_none_exclusion_mixed_legacy_bundles(tmp_path: Path) -> None:
    """Two legacy bundles: one with None acoustic KPI, one with an in-band value.

    The None is excluded from the aggregate median (standard behaviour for missing
    evidence).  The aggregate is therefore non-None — the single in-band value.
    The verdict stands on its own merits ('pass'); 'legacy-skip' must NOT be applied
    because the aggregate KPI is non-None (the failure is not caused by missing
    evidence — there is no failure at all).

    Route: real bundle dirs via subprocess — exercises the REAL aggregate-median code
    path inside main() (``values = [r[m] for r in rows if r[m] is not None]``).

    Also asserts the inverse path (all-None → 'legacy-skip') using bundle_a alone,
    confirming the two behaviours are distinct.

    Design: uses leg_loudness_delta_db (none_ok=False, band [−6, 6]) because that is
    the only acoustic metric whose None value produces 'fail' (the precondition for
    legacy-skip).  bundle_a has no WAVs → None.  bundle_b has equal-amplitude user
    and agent WAVs → delta ≈ 0.0 dB (in-band).  --metrics leg_loudness_delta_db scopes
    the exit-code gate to the acoustic metric under test.
    """
    bundle_a = _make_legacy_bundle_no_wavs(tmp_path, "mixed_a_no_wavs")
    bundle_b = tmp_path / "mixed_b_equal_wavs"
    bundle_b.mkdir()
    (bundle_b / "manifest.json").write_text(json.dumps({"channels": {}}), encoding="utf-8")
    # Equal-amplitude WAVs → leg_loudness_delta_db ≈ 0.0 dB (well within [−6, 6])
    _write_wav(bundle_b / "user.wav", amplitude=0.5)
    _write_wav(bundle_b / "agent.wav", amplitude=0.5)
    events: list[dict] = []
    t = 0.0
    for _ in range(2):
        events.append({"timestamp_ms": t, "type": "user_speech_start"})
        t += 1000.0
        events.append({"timestamp_ms": t, "type": "user_speech_end"})
        t += 300.0
        events.append({"timestamp_ms": t, "type": "agent_speech_start"})
        t += 1000.0
        events.append({"timestamp_ms": t, "type": "agent_speech_end"})
        t += 300.0
    _write_jsonl(bundle_b / "bus_events.jsonl", events)
    _write_jsonl(bundle_b / "audit_log.jsonl", [])

    base_flags = [
        sys.executable,
        "scripts/realism_kpis.py",
        "--gate",
        "scored",
        "--baseline-allow",
        "legacy",
        "--metrics",
        "leg_loudness_delta_db",
        "--json",
    ]

    # --- Inverse path: bundle_a alone → all-None → 'legacy-skip', exit 0 ---
    r_single = subprocess.run(
        base_flags[:2] + [str(bundle_a)] + base_flags[2:],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert r_single.returncode == 0, (
        f"[single] expected exit 0 (legacy-skip); stdout:\n{r_single.stdout}\n"
        f"stderr:\n{r_single.stderr}"
    )
    d_single = json.loads(r_single.stdout)
    assert d_single["verdicts"]["leg_loudness_delta_db"] == "legacy-skip", (
        f"[single] expected legacy-skip, got {d_single['verdicts']['leg_loudness_delta_db']!r}"
    )

    # --- Mixed path: both bundles → None excluded, aggregate = 0.0, 'pass', exit 0 ---
    r_mixed = subprocess.run(
        base_flags[:2] + [str(bundle_a), str(bundle_b)] + base_flags[2:],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert r_mixed.returncode == 0, (
        f"[mixed] expected exit 0; stdout:\n{r_mixed.stdout}\nstderr:\n{r_mixed.stderr}"
    )
    d_mixed = json.loads(r_mixed.stdout)
    verdict = d_mixed["verdicts"]["leg_loudness_delta_db"]
    assert verdict == "pass", (
        f"[mixed] expected 'pass' (aggregate non-None, in-band), got {verdict!r}\n"
        f"full verdicts: {d_mixed['verdicts']}"
    )
    # Confirm legacy-skip was NOT applied
    assert verdict != "legacy-skip", (
        "[mixed] legacy-skip must not be applied when aggregate is non-None"
    )
    # Confirm the per-trial KPI row for bundle_a has None (it contributed None)
    kpis_by_trial = {k["trial_id"]: k for k in d_mixed["kpis"]}
    assert kpis_by_trial["mixed_a_no_wavs"]["leg_loudness_delta_db"] is None, (
        "bundle_a (no WAVs) should have None for leg_loudness_delta_db in per-trial KPIs"
    )
    # Confirm bundle_b has a near-zero value (equal-amplitude WAVs)
    b_val = kpis_by_trial["mixed_b_equal_wavs"]["leg_loudness_delta_db"]
    assert b_val is not None, "bundle_b should have a non-None leg_loudness_delta_db"
    assert abs(b_val) < 1.0, f"bundle_b equal-amplitude WAVs should give delta ≈ 0 dB, got {b_val}"


def test_v2_bundle_none_acoustic_is_fail(tmp_path: Path) -> None:
    """v2 bundle (format_version=2) with no WAVs → 'fail', not 'legacy-skip'.

    'legacy-skip' requires the bundle to lack format_version >= 2.  A proper v2
    bundle with a missing acoustic KPI gets the standard 'fail' verdict.

    Design: --metrics leg_loudness_delta_db scopes exit-code to the acoustic metric.
    """
    bundle = _make_v2_bundle_no_wavs(tmp_path, "v2_no_wavs")
    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle),
            "--gate",
            "scored",
            "--baseline-allow",
            "legacy",
            "--metrics",
            "leg_loudness_delta_db",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert result.returncode == 1, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    data = json.loads(result.stdout)
    assert data["verdicts"]["leg_loudness_delta_db"] == "fail", (
        f"expected fail for v2 bundle with None acoustic KPI, "
        f"got {data['verdicts']['leg_loudness_delta_db']!r}"
    )


# ---------------------------------------------------------------------------
# (f) I2 regression: per-bundle histogram extraction (no cross-bundle corruption)
# ---------------------------------------------------------------------------


def test_per_bundle_histogram_gap_count_two_bundles(tmp_path: Path) -> None:
    """Two bundles with known gap counts: merged histogram = sum of per-bundle counts.

    Regression for the cross-bundle histogram corruption bug where concatenating
    all bus events before extraction interleaves spans across trials and can
    fabricate phantom overlaps or destroy gaps.

    Bundle A: 250 ms gaps, n_turns=3 → 5 gaps, 0 overlaps.
    Bundle B: same pattern but different timestamps (starts at 1_000_000 ms offset)
              → also 5 gaps, 0 overlaps.

    Correct merged histogram: 10 gap counts, 0 overlap counts.
    Old (broken) code: would interleave the two bundles' spans, potentially
    fabricating overlaps and producing wrong gap counts.
    """
    from eval_metrics import load_bus_events

    from scripts.realism_kpis import _extract_timing_values, compute_histograms_from_values

    bundle_a = _make_bundle(tmp_path, "hist_a", gap_ms=250.0, n_turns=3)
    bundle_b = _make_bundle(tmp_path, "hist_b", gap_ms=250.0, n_turns=3)

    merged_vals: dict[str, list[float]] = {"gap_ms": [], "overlap_ms": [], "ipu_ms": []}
    for bundle in (bundle_a, bundle_b):
        bus = load_bus_events(bundle / "bus_events.jsonl")
        bv = _extract_timing_values(bus)
        for k in merged_vals:
            merged_vals[k].extend(bv[k])

    hists = compute_histograms_from_values(merged_vals)

    assert sum(hists["gap_ms"]["counts"]) == 10, (
        f"expected 10 gaps (5 per bundle), got {sum(hists['gap_ms']['counts'])}"
    )
    assert sum(hists["overlap_ms"]["counts"]) == 0, (
        f"expected 0 overlaps (sequential speech in both bundles), "
        f"got {sum(hists['overlap_ms']['counts'])} — old code fabricates ≥1"
    )


def test_per_bundle_via_subprocess_two_bundles_no_overlaps(tmp_path: Path) -> None:
    """Subprocess test: two sequential-speech bundles → --json histograms have 0 overlap counts.

    This exercises the actual main() code path (not just the helper).
    """
    bundle_a = _make_bundle(tmp_path, "sub_a", gap_ms=250.0, n_turns=3)
    bundle_b = _make_bundle(tmp_path, "sub_b", gap_ms=250.0, n_turns=3)

    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle_a),
            str(bundle_b),
            "--gate",
            "realism",
            "--metrics",
            "pause_ratio",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert result.returncode == 0, f"stderr:\n{result.stderr}"
    data = json.loads(result.stdout)
    overlap_counts = sum(data["histograms"]["overlap_ms"]["counts"])
    assert overlap_counts == 0, (
        f"expected 0 overlap counts for two sequential-speech bundles, got {overlap_counts}"
    )
    gap_counts = sum(data["histograms"]["gap_ms"]["counts"])
    assert gap_counts == 10, f"expected 10 gap counts (5 per bundle), got {gap_counts}"


# ---------------------------------------------------------------------------
# (g) I4: --gate fails on any bundle-load failure
# ---------------------------------------------------------------------------


def test_gate_load_failure_exits_one(tmp_path: Path) -> None:
    """--gate exits 1 when ANY bundle fails to load, even if other bundles succeed.

    Regression for the silent-partial-gate bug: the old logic only exited 1
    when ALL bundles failed (``failures and not rows``).
    """
    bundle_a = _make_bundle(tmp_path, "good_bundle", gap_ms=250.0, n_turns=3)
    nonexistent = str(tmp_path / "nonexistent_bundle")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle_a),
            nonexistent,
            "--gate",
            "realism",
            "--metrics",
            "pause_ratio",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert result.returncode == 1, (
        f"expected exit 1 on bundle-load failure under --gate; "
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


def test_gate_load_failure_disclosed_in_stdout(tmp_path: Path) -> None:
    """When a bundle fails to load under --gate, the failure path appears in stdout."""
    bundle_a = _make_bundle(tmp_path, "good_bundle2", gap_ms=250.0, n_turns=3)
    nonexistent = str(tmp_path / "missing_bundle")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle_a),
            nonexistent,
            "--gate",
            "realism",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert result.returncode == 1
    assert "FAILURES" in result.stdout or "missing_bundle" in result.stdout, (
        f"expected failure disclosure in stdout:\n{result.stdout}"
    )


def test_gate_load_failure_disclosed_in_json(tmp_path: Path) -> None:
    """When a bundle fails to load under --gate --json, 'load_failures' field is present."""
    bundle_a = _make_bundle(tmp_path, "good_bundle3", gap_ms=250.0, n_turns=3)
    nonexistent = str(tmp_path / "json_missing_bundle")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/realism_kpis.py",
            str(bundle_a),
            nonexistent,
            "--gate",
            "realism",
            "--metrics",
            "pause_ratio",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd="/home/user/gemini-live-eval",
    )
    assert result.returncode == 1
    data = json.loads(result.stdout)
    assert "load_failures" in data, (
        f"expected 'load_failures' key in JSON output; got keys: {list(data.keys())}"
    )
    assert any("json_missing_bundle" in f for f in data["load_failures"]), (
        f"expected missing bundle path in load_failures: {data['load_failures']}"
    )
