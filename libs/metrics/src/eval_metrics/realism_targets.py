"""Frozen numeric target bands for realism evaluation (Task 7).

Per-metric pass/fail/n/a verdicts based on brief-specified literature bands.
Used by Task 8 (KPI gating) to judge trial realism against baseline expectations.

Each TargetBand is immutable and carries:
- metric: exact field name from realism_kpis.py output
- lo, hi: bounds (None = unbounded); None KPI value -> 'fail' unless none_ok
- unit: display unit (e.g. "wps", "dB", "%")
- source: citation string (non-empty)
- applies_to: "scored" | "realism" | "both"
- none_ok: True if None KPI values are acceptable (e.g. user_snr_db with no scene)
- reserved: True if band is reserved (always yields 'n/a' regardless of KPI value)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TargetBand:
    """Immutable realism target band with evaluate() verdict logic."""

    metric: str  # field name from realism_kpis output
    lo: float | None  # lower bound (None = unbounded)
    hi: float | None  # upper bound (None = unbounded)
    unit: str  # display unit
    source: str  # non-empty citation string
    applies_to: str  # "scored" | "realism" | "both"
    none_ok: bool = False  # True if None KPI values should yield 'n/a' (e.g. user_snr_db)
    reserved: bool = False  # True if band is reserved (always yields 'n/a' regardless of value)

    def __post_init__(self) -> None:
        """Validate that source is non-empty."""
        if not self.source or not self.source.strip():
            raise ValueError(f"source must be non-empty for metric {self.metric}")

    def evaluate(self, kpi_value: float | None) -> str:
        """Return 'pass' | 'fail' | 'n/a' for this band given a KPI value.

        - Reserved band: always 'n/a' regardless of value
        - None value: 'fail' unless none_ok=True (then 'n/a')
        - Out of bounds: 'fail'
        - Inside bounds: 'pass'
        """
        if self.reserved:
            return "n/a"

        if kpi_value is None:
            return "n/a" if self.none_ok else "fail"

        # Check bounds
        if self.lo is not None and kpi_value < self.lo:
            return "fail"
        if self.hi is not None and kpi_value > self.hi:
            return "fail"
        return "pass"


# Literature-sourced bands from Task 7 brief
# Field names verified against realism_kpis.py output

_BANDS = (
    TargetBand(
        metric="speech_rate_wps",
        lo=2.0,
        hi=3.3,
        unit="wps",
        source="Brief: 2.0–3.3 words/sec (≈3.3–5.9 syl/s literature baseline)",
        applies_to="both",
    ),
    TargetBand(
        metric="filler_density_pct",
        lo=2.0,
        hi=6.0,
        unit="%",
        source="Brief: 2–6% filler ratio (um/uh) literature baseline",
        applies_to="realism",
    ),
    TargetBand(
        metric="pause_ratio",
        lo=0.10,
        hi=0.45,
        unit="ratio",
        source="Brief: 0.10–0.45 pause ratio literature baseline",
        applies_to="both",
    ),
    TargetBand(
        metric="overlap_pct",
        lo=5.0,
        hi=15.0,
        unit="%",
        source="Brief: 5–15% overlap (realism); 0–1% (scored)",
        applies_to="realism",
    ),
    TargetBand(
        metric="overlap_pct",
        lo=0.0,
        hi=1.0,
        unit="%",
        source="Brief: 5–15% overlap (realism); 0–1% (scored)",
        applies_to="scored",
    ),
    TargetBand(
        metric="interruption_density_per_min",
        lo=0.5,
        hi=6.0,
        unit="/min",
        source="Brief: 0.5–6 yields+barge-ins+backchannels/min literature baseline",
        applies_to="realism",
    ),
    TargetBand(
        metric="leg_loudness_delta_db",
        lo=-6.0,
        hi=6.0,
        unit="dB",
        source="Brief: −6–6 dB user vs agent_heard loudness delta literature baseline",
        applies_to="both",
    ),
    TargetBand(
        metric="snr_db_user",
        lo=None,
        hi=None,
        unit="dB",
        source="Brief: scene-declared ±4 dB SNR (reserved; Task 11 corpus calibration)",
        applies_to="both",
        none_ok=True,  # No scene -> 'n/a'
        reserved=True,  # Reserved until Task 11 corpus calibration sets the band
    ),
    TargetBand(
        metric="timing_miss_rate",
        lo=None,
        hi=None,
        unit="",
        source="Brief: reserved, Phase 2 metric",
        applies_to="both",
        none_ok=True,
        reserved=True,  # Reserved -> always 'n/a'
    ),
    TargetBand(
        metric="gap_median_ms",
        lo=100.0,
        hi=350.0,
        unit="ms",
        source=(
            "Brief: 100–350 ms gap median (realism); reserved pending Phase 2 FTO semantics"
            " (Task 8 emits the field; band activation deferred to Phase 2)"
        ),
        applies_to="realism",
        none_ok=True,
        reserved=True,  # Reserved until Phase 2 emits field
    ),
)

# Suite-specific exports
SCORED_SUITE: tuple[TargetBand, ...] = tuple(
    b for b in _BANDS if b.applies_to in ("scored", "both")
)
REALISM_SUITE: tuple[TargetBand, ...] = tuple(
    b for b in _BANDS if b.applies_to in ("realism", "both")
)


def evaluate(kpis: dict[str, float | None], suite: str) -> dict[str, str]:
    """Evaluate all metrics for a given suite.

    Args:
        kpis: dict mapping metric field name -> float | None
        suite: "scored" | "realism"

    Returns:
        dict mapping metric -> "pass" | "fail" | "n/a"

    Semantics:
    - Returns "n/a" immediately for reserved bands (regardless of KPI value)
    - Returns "pass" if KPI is inside the band bounds
    - Returns "fail" if KPI is outside bounds or is None (unless none_ok)
    - Returns "n/a" if KPI is None and band has none_ok=True (scene-relative)
    - Excludes metrics whose applies_to excludes this suite
    """
    bands = SCORED_SUITE if suite == "scored" else REALISM_SUITE
    result: dict[str, str] = {}
    seen_metrics = set()

    for band in bands:
        # Skip duplicate metrics (only process first band per metric per suite)
        if band.metric in seen_metrics:
            continue
        seen_metrics.add(band.metric)

        kpi_value = kpis.get(band.metric)

        # Evaluate using the band's logic
        result[band.metric] = band.evaluate(kpi_value)

    return result
