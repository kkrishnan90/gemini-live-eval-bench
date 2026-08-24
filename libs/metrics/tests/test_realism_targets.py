"""Tests for realism target bands (Task 7)."""

import pytest
from eval_metrics.realism_targets import (
    REALISM_SUITE,
    SCORED_SUITE,
    TargetBand,
    evaluate,
)


class TestTargetBand:
    """TargetBand immutability and source validation."""

    def test_frozen_dataclass(self):
        """TargetBand is immutable (frozen=True)."""
        band = TargetBand(
            metric="test_metric",
            lo=1.0,
            hi=2.0,
            unit="units",
            source="Test source",
            applies_to="both",
        )
        with pytest.raises(AttributeError):
            band.metric = "changed"  # type: ignore

    def test_source_required_non_empty(self):
        """Empty or None source raises ValueError."""
        with pytest.raises(ValueError, match="source must be non-empty"):
            TargetBand(
                metric="test",
                lo=1.0,
                hi=2.0,
                unit="units",
                source="",
                applies_to="both",
            )

        with pytest.raises(ValueError, match="source must be non-empty"):
            TargetBand(
                metric="test",
                lo=1.0,
                hi=2.0,
                unit="units",
                source="   ",
                applies_to="both",
            )


class TestBandEvaluate:
    """TargetBand.evaluate() verdict logic."""

    def test_pass_inside_bounds(self):
        """KPI inside [lo, hi] returns 'pass'."""
        band = TargetBand(
            metric="test",
            lo=1.0,
            hi=5.0,
            unit="units",
            source="Test",
            applies_to="both",
        )
        assert band.evaluate(3.0) == "pass"
        assert band.evaluate(1.0) == "pass"  # boundary inclusive
        assert band.evaluate(5.0) == "pass"  # boundary inclusive

    def test_fail_outside_bounds(self):
        """KPI outside [lo, hi] returns 'fail'."""
        band = TargetBand(
            metric="test",
            lo=1.0,
            hi=5.0,
            unit="units",
            source="Test",
            applies_to="both",
        )
        assert band.evaluate(0.5) == "fail"
        assert band.evaluate(5.5) == "fail"

    def test_fail_on_none_by_default(self):
        """None KPI value returns 'fail' unless none_ok=True."""
        band = TargetBand(
            metric="test",
            lo=1.0,
            hi=5.0,
            unit="units",
            source="Test",
            applies_to="both",
            none_ok=False,
        )
        assert band.evaluate(None) == "fail"

    def test_na_on_none_when_none_ok(self):
        """None KPI value returns 'n/a' when none_ok=True."""
        band = TargetBand(
            metric="test",
            lo=1.0,
            hi=5.0,
            unit="units",
            source="Test",
            applies_to="both",
            none_ok=True,
        )
        assert band.evaluate(None) == "n/a"

    def test_unbounded_lo(self):
        """lo=None allows any value below hi."""
        band = TargetBand(
            metric="test",
            lo=None,
            hi=10.0,
            unit="units",
            source="Test",
            applies_to="both",
        )
        assert band.evaluate(-999.0) == "pass"
        assert band.evaluate(0.0) == "pass"
        assert band.evaluate(10.0) == "pass"
        assert band.evaluate(10.1) == "fail"

    def test_unbounded_hi(self):
        """hi=None allows any value above lo."""
        band = TargetBand(
            metric="test",
            lo=10.0,
            hi=None,
            unit="units",
            source="Test",
            applies_to="both",
        )
        assert band.evaluate(10.0) == "pass"
        assert band.evaluate(100.0) == "pass"
        assert band.evaluate(999.0) == "pass"
        assert band.evaluate(9.9) == "fail"


class TestSuiteExports:
    """SCORED_SUITE and REALISM_SUITE filtering."""

    def test_scored_suite_contains_both_and_scored(self):
        """SCORED_SUITE includes bands with applies_to='scored' or 'both'."""
        applies_to_set = {b.applies_to for b in SCORED_SUITE}
        assert "both" in applies_to_set or "scored" in applies_to_set

    def test_realism_suite_contains_both_and_realism(self):
        """REALISM_SUITE includes bands with applies_to='realism' or 'both'."""
        applies_to_set = {b.applies_to for b in REALISM_SUITE}
        assert "both" in applies_to_set or "realism" in applies_to_set

    def test_overlap_pct_in_both_suites(self):
        """overlap_pct appears in both suites with different bounds."""
        scored_overlap = [b for b in SCORED_SUITE if b.metric == "overlap_pct"]
        realism_overlap = [b for b in REALISM_SUITE if b.metric == "overlap_pct"]
        assert len(scored_overlap) == 1
        assert len(realism_overlap) == 1
        assert scored_overlap[0].hi == 1.0  # scored: 0–1%
        assert realism_overlap[0].hi == 15.0  # realism: 5–15%

    def test_no_overlap_pct_in_other_band(self):
        """scored suite has overlap_pct with 0–1%; realism has 5–15%."""
        scored_overlaps = [b for b in SCORED_SUITE if b.metric == "overlap_pct"]
        for band in scored_overlaps:
            assert band.applies_to in ("scored", "both")


class TestEvaluateFunction:
    """evaluate(kpis, suite) returns verdicts for all applicable metrics."""

    def test_evaluate_scored_suite_pass(self):
        """In-band KPIs return 'pass' for scored suite."""
        kpis = {
            "speech_rate_wps": 2.5,
            "pause_ratio": 0.25,
            "leg_loudness_delta_db": 0.0,
            "overlap_pct": 0.5,
        }
        result = evaluate(kpis, "scored")
        assert result.get("speech_rate_wps") == "pass"
        assert result.get("pause_ratio") == "pass"
        assert result.get("leg_loudness_delta_db") == "pass"
        assert result.get("overlap_pct") == "pass"

    def test_evaluate_realism_suite_pass(self):
        """In-band KPIs return 'pass' for realism suite."""
        kpis = {
            "speech_rate_wps": 2.5,
            "filler_density_pct": 4.0,
            "pause_ratio": 0.25,
            "overlap_pct": 10.0,
            "interruption_density_per_min": 3.0,
            "leg_loudness_delta_db": 0.0,
        }
        result = evaluate(kpis, "realism")
        assert result.get("speech_rate_wps") == "pass"
        assert result.get("filler_density_pct") == "pass"
        assert result.get("pause_ratio") == "pass"
        assert result.get("overlap_pct") == "pass"
        assert result.get("interruption_density_per_min") == "pass"
        assert result.get("leg_loudness_delta_db") == "pass"

    def test_evaluate_out_of_bounds_fail(self):
        """Out-of-bounds KPIs return 'fail'."""
        kpis = {
            "speech_rate_wps": 5.0,  # above 3.3
            "filler_density_pct": 10.0,  # above 6.0
        }
        result = evaluate(kpis, "realism")
        assert result.get("speech_rate_wps") == "fail"
        assert result.get("filler_density_pct") == "fail"

    def test_evaluate_none_kpi_fail_unless_none_ok(self):
        """None KPI returns 'fail' unless band has none_ok=True."""
        kpis = {
            "speech_rate_wps": None,  # required metric, none_ok=False by default
        }
        result = evaluate(kpis, "scored")
        assert result.get("speech_rate_wps") == "fail"

    def test_evaluate_none_kpi_na_when_none_ok(self):
        """None KPI returns 'n/a' for reserved/scene-relative metrics."""
        kpis = {
            "snr_db_user": None,  # reserved (Task 11), none_ok=True
            "gap_median_ms": None,  # reserved Phase 2 FTO, none_ok=True
            "timing_miss_rate": None,  # reserved Phase 2, none_ok=True
        }
        result = evaluate(kpis, "realism")
        assert result.get("snr_db_user") == "n/a"
        assert result.get("timing_miss_rate") == "n/a"
        assert result.get("gap_median_ms") == "n/a"

    def test_evaluate_suite_filtering(self):
        """Metrics not applicable to suite are excluded from result."""
        kpis = {
            "filler_density_pct": 4.0,  # only in realism suite
        }
        result = evaluate(kpis, "scored")
        # filler_density_pct applies_to "realism", so not in scored result
        assert "filler_density_pct" not in result

        result = evaluate(kpis, "realism")
        assert result.get("filler_density_pct") == "pass"

    def test_evaluate_reserved_metrics_na(self):
        """Reserved metrics always return 'n/a' regardless of KPI value."""
        # With concrete values
        kpis = {
            "timing_miss_rate": 0.05,  # Reserved -> 'n/a' even with value
            "gap_median_ms": 200.0,  # Reserved -> 'n/a' even in-band
            "snr_db_user": 25.0,  # Reserved -> 'n/a' even for non-None value
        }
        result = evaluate(kpis, "realism")
        assert result.get("timing_miss_rate") == "n/a"
        assert result.get("gap_median_ms") == "n/a"
        assert result.get("snr_db_user") == "n/a", (
            "snr_db_user must be 'n/a' for non-None values (reserved until Task 11)"
        )

        # With None values
        kpis = {
            "timing_miss_rate": None,  # Reserved -> 'n/a'
            "gap_median_ms": None,  # Reserved -> 'n/a'
            "snr_db_user": None,  # Reserved -> 'n/a'
        }
        result = evaluate(kpis, "realism")
        assert result.get("timing_miss_rate") == "n/a"
        assert result.get("gap_median_ms") == "n/a"
        assert result.get("snr_db_user") == "n/a"

    def test_evaluate_missing_kpi_key(self):
        """Missing KPI key is treated as None."""
        kpis: dict[str, float | None] = {}
        result = evaluate(kpis, "scored")
        # If a required metric is missing, it should be treated as None -> 'fail'
        assert result.get("speech_rate_wps") == "fail"


class TestBriefBands:
    """Verify all brief-specified bands are present with correct values."""

    def test_speech_rate_wps_band(self):
        """2.0–3.3 wps 'both' band present."""
        bands = [b for b in SCORED_SUITE + REALISM_SUITE if b.metric == "speech_rate_wps"]
        assert any(b.lo == 2.0 and b.hi == 3.3 and b.applies_to == "both" for b in bands)

    def test_filler_density_pct_band(self):
        """2–6% 'realism' band present."""
        bands = [b for b in REALISM_SUITE if b.metric == "filler_density_pct"]
        assert any(b.lo == 2.0 and b.hi == 6.0 and b.applies_to == "realism" for b in bands)

    def test_pause_ratio_band(self):
        """0.10–0.45 'both' band present."""
        bands = [b for b in SCORED_SUITE + REALISM_SUITE if b.metric == "pause_ratio"]
        assert any(b.lo == 0.10 and b.hi == 0.45 and b.applies_to == "both" for b in bands)

    def test_overlap_pct_bands(self):
        """5–15% 'realism' and 0–1% 'scored' bands present."""
        realism_bands = [b for b in REALISM_SUITE if b.metric == "overlap_pct"]
        scored_bands = [b for b in SCORED_SUITE if b.metric == "overlap_pct"]
        assert any(
            b.lo == 5.0 and b.hi == 15.0 and b.applies_to == "realism" for b in realism_bands
        )
        assert any(b.lo == 0.0 and b.hi == 1.0 and b.applies_to == "scored" for b in scored_bands)

    def test_interruption_density_band(self):
        """0.5–6 /min 'realism' band present."""
        bands = [b for b in REALISM_SUITE if b.metric == "interruption_density_per_min"]
        assert any(b.lo == 0.5 and b.hi == 6.0 and b.applies_to == "realism" for b in bands)

    def test_leg_loudness_delta_band(self):
        """−6–6 dB 'both' band present."""
        bands = [b for b in SCORED_SUITE + REALISM_SUITE if b.metric == "leg_loudness_delta_db"]
        assert any(b.lo == -6.0 and b.hi == 6.0 and b.applies_to == "both" for b in bands)

    def test_snr_db_user_band_reserved(self):
        """snr_db_user 'both' band present, reserved=True and none_ok=True."""
        bands = [b for b in SCORED_SUITE + REALISM_SUITE if b.metric == "snr_db_user"]
        assert any(b.applies_to == "both" and b.none_ok is True for b in bands)
        # reserved=True: always n/a until Task 11 corpus calibration
        assert any(b.reserved is True for b in bands)

    def test_timing_miss_rate_reserved(self):
        """timing_miss_rate reserved band present with none_ok=True."""
        bands = [b for b in SCORED_SUITE + REALISM_SUITE if b.metric == "timing_miss_rate"]
        assert any(b.applies_to == "both" and b.none_ok is True for b in bands)

    def test_gap_median_ms_reserved(self):
        """gap_median_ms 100–350 'realism' band present with none_ok=True."""
        bands = [b for b in REALISM_SUITE if b.metric == "gap_median_ms"]
        assert any(
            b.lo == 100.0 and b.hi == 350.0 and b.applies_to == "realism" and b.none_ok is True
            for b in bands
        )

    def test_all_bands_have_sources(self):
        """Every band has a non-empty source."""
        for band in SCORED_SUITE + REALISM_SUITE:
            assert band.source and band.source.strip()
