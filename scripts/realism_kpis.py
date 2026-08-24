"""Per-trial objective realism KPIs (realism plan A1).

Reads one or more frozen trial artifact bundles (``bus_events.jsonl`` +
``audit_log.jsonl`` + per-leg WAVs as written by ``audiobus.recorder``) and
computes the objective realism indicators per trial:

* speech rate — words (trace text) per second of actual speech
* pause ratio — share of the call with no leg speaking
* filler density — um/uh-family tokens as % of words
* overlap % — seconds both legs speak simultaneously
* SNR estimate — speech-active vs silence-frame RMS delta on user.wav
* leg loudness delta — user.wav RMS vs agent_heard.wav (fallback agent.wav)
* interruption density — yields + caller barge-ins + backchannels/min (F5)

numpy-only analysis over stdlib-read WAVs; no network, no judge calls.

Usage::

    python scripts/realism_kpis.py artifacts/run-a/trial-1 artifacts/run-b/trial-7 [--json]

Missing evidence degrades to ``null`` fields, never an error — a trial
bundle without WAVs still yields the transcript-side KPIs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import wave
from pathlib import Path

import numpy as np
from eval_metrics import (
    REALISM_SUITE,
    SCORED_SUITE,
    build_trace,
    evaluate,
    interruption_counts,
    interruption_density,
    load_audit_events,
    load_bus_events,
)

# Filler family: stretched um/uh/erm tokens only ("hmm" is often lexical).
FILLER_RE = re.compile(r"\b(?:u+m+|u+h+|e+r+m+)\b", re.IGNORECASE)

FRAME_MS = 30.0  # RMS frame for acoustic KPIs

# Metrics whose values are derived from WAV files (acoustic evidence).
# These are eligible for the 'legacy-skip' downgrade when --baseline-allow legacy
# is set and the bundle is a legacy artifact (manifest lacks format_version >= 2).
ACOUSTIC_METRICS: frozenset[str] = frozenset({"snr_db_user", "leg_loudness_delta_db"})

# dGSLM-convention inter-pausal unit (IPU) silence threshold: gaps ≤ this value
# are treated as within-IPU hesitations; gaps > this split a new IPU.
IPU_SILENCE_MS = 180.0


def read_wav_mono(path: Path) -> tuple[np.ndarray, int] | None:
    """Load a PCM WAV as mono float64 in [-1, 1]; None if unreadable."""
    try:
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2:
                return None
            channels = w.getnchannels()
            rate = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
    except (wave.Error, EOFError, FileNotFoundError, OSError):
        return None
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    return x / 32768.0, rate


def frame_rms(x: np.ndarray, rate: int, frame_ms: float = FRAME_MS) -> np.ndarray:
    """Non-overlapping frame-wise RMS of a mono signal."""
    frame_len = max(1, int(rate * frame_ms / 1000))
    n_frames = x.size // frame_len
    if n_frames == 0:
        return np.empty(0)
    frames = x[: n_frames * frame_len].reshape(n_frames, frame_len)
    return np.sqrt((frames**2).mean(axis=1))


def loudness_dbfs(x: np.ndarray) -> float:
    """Whole-file RMS level in dBFS, floored at -120."""
    rms = math.sqrt(float(np.mean(x**2))) if x.size else 0.0
    return max(-120.0, 20.0 * math.log10(max(rms, 1e-9)))


def estimate_snr_db(x: np.ndarray, rate: int) -> float | None:
    """Crude SNR: mean speech-frame power / mean silence-frame power.

    Frames are classified by a dB threshold set above the 10th-percentile
    floor (noise) at 25% of the floor-to-95th-percentile span, min +6 dB.
    Needs both populations present, else None.
    """
    rms = frame_rms(x, rate)
    if rms.size < 4:
        return None
    power = np.maximum(rms**2, 1e-12)
    db = 10.0 * np.log10(power)
    floor_db, peak_db = float(np.percentile(db, 10)), float(np.percentile(db, 95))
    threshold = floor_db + max(6.0, 0.25 * (peak_db - floor_db))
    speech = power[db > threshold]
    silence = power[db <= threshold]
    if speech.size == 0 or silence.size == 0:
        return None
    return float(10.0 * np.log10(speech.mean() / silence.mean()))


def _merge(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _total(spans: list[tuple[float, float]]) -> float:
    return sum(end - start for start, end in spans)


def _overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _extract_timing_values(bus_events: list) -> dict[str, list[float]]:
    """Extract raw timing lists for gaps, overlaps, and IPU durations.

    Gaps: delta from one leg's *_speech_end to the immediately following
    *_speech_start of the other leg.  Computed by sorting all spans by start
    time and, for each span, finding the next span of the opposite leg.

    Overlaps: when the next other-leg span starts *before* the current span
    ends (negative gap), the absolute value is recorded in ``overlap_ms``.

    IPUs (Inter-Pausal Units): same-leg spans are merged when the silence
    between consecutive spans is ≤ ``IPU_SILENCE_MS``; each merged group is
    one IPU whose duration is end − start of the group.
    """
    user_spans: list[tuple[float, float]] = []
    agent_spans: list[tuple[float, float]] = []
    open_user: float | None = None
    open_agent: float | None = None

    for e in sorted(bus_events, key=lambda ev: ev.timestamp_ms):
        t = e.timestamp_ms
        if e.type == "user_speech_start":
            open_user = t
        elif e.type == "user_speech_end" and open_user is not None:
            user_spans.append((open_user, t))
            open_user = None
        elif e.type == "agent_speech_start":
            open_agent = t
        elif e.type in ("agent_speech_end", "interrupted") and open_agent is not None:
            agent_spans.append((open_agent, t))
            open_agent = None

    # Cross-leg gaps / overlaps: sorted by span start; for each span find the
    # chronologically next span of the opposite leg and compute the delta
    # (start_other − end_this).  Positive → silence gap; negative → overlap.
    all_spans = [(s, e, "user") for s, e in user_spans] + [(s, e, "agent") for s, e in agent_spans]
    all_spans.sort(key=lambda x: x[0])

    gap_vals: list[float] = []
    overlap_vals: list[float] = []

    for i, (_s1, e1, leg1) in enumerate(all_spans):
        other = "agent" if leg1 == "user" else "user"
        for _s2, _e2, leg2 in all_spans[i + 1 :]:
            if leg2 == other:
                delta = _s2 - e1
                if delta >= 0:
                    gap_vals.append(delta)
                else:
                    overlap_vals.append(-delta)
                break

    # IPUs: within each leg, merge consecutive spans when silence ≤ IPU_SILENCE_MS.
    ipu_durations: list[float] = []
    for spans in (sorted(user_spans), sorted(agent_spans)):
        if not spans:
            continue
        cur_s, cur_e = spans[0]
        for s, e in spans[1:]:
            if s - cur_e > IPU_SILENCE_MS:
                ipu_durations.append(cur_e - cur_s)
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        ipu_durations.append(cur_e - cur_s)

    return {"gap_ms": gap_vals, "overlap_ms": overlap_vals, "ipu_ms": ipu_durations}


def _hist(values: list[float]) -> dict:
    """Histogram one list of floats into bin_edges + counts."""
    if not values:
        return {"bin_edges": [], "counts": []}
    arr = np.array(values, dtype=float)
    lo, hi = float(arr.min()), float(arr.max())
    if lo == hi:
        # All identical: single bin spanning ±0.5 to avoid zero-width range.
        return {"bin_edges": [lo - 0.5, hi + 0.5], "counts": [len(values)]}
    n_bins = min(20, len(values))
    counts, edges = np.histogram(arr, bins=n_bins)
    return {"bin_edges": edges.tolist(), "counts": counts.tolist()}


def compute_histograms(bus_events: list) -> dict:
    """Compute cross-leg timing histograms from raw bus events (single bundle).

    Args:
        bus_events: list of BusEvent objects as returned by ``load_bus_events()``.

    Returns:
        ``{"gap_ms": hist, "overlap_ms": hist, "ipu_ms": hist}`` where each
        *hist* is ``{"bin_edges": [...], "counts": [...]}``.  Empty lists are
        returned when there are no samples for a channel.
    """
    vals = _extract_timing_values(bus_events)
    return {k: _hist(v) for k, v in vals.items()}


def compute_histograms_from_values(vals: dict[str, list[float]]) -> dict:
    """Compute cross-leg timing histograms from pre-extracted per-bundle value lists.

    Args:
        vals: dict mapping channel key (``"gap_ms"``, ``"overlap_ms"``,
              ``"ipu_ms"``) to a concatenated list of float values collected
              PER BUNDLE via ``_extract_timing_values()``.  Concatenating value
              lists (not raw events) preserves per-bundle span boundaries so
              cross-bundle interleaving cannot fabricate phantom overlaps or
              destroy real gaps.

    Returns:
        ``{"gap_ms": hist, "overlap_ms": hist, "ipu_ms": hist}`` where each
        *hist* is ``{"bin_edges": [...], "counts": [...]}``.
    """
    return {k: _hist(v) for k, v in vals.items()}


def speech_spans(
    events: list,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Merged (user, agent) speech spans from raw bus events.

    ALL caller spans count here — including un-indexed backchannel murmurs —
    because these KPIs describe the acoustic signal, not turn structure.
    """
    user: list[tuple[float, float]] = []
    agent: list[tuple[float, float]] = []
    open_user: float | None = None
    open_agent: float | None = None
    for e in sorted(events, key=lambda ev: ev.timestamp_ms):
        etype = e.type
        if etype == "user_speech_start":
            open_user = e.timestamp_ms
        elif etype == "user_speech_end" and open_user is not None:
            user.append((open_user, e.timestamp_ms))
            open_user = None
        elif etype == "agent_speech_start":
            open_agent = e.timestamp_ms
        elif etype in ("agent_speech_end", "interrupted") and open_agent is not None:
            agent.append((open_agent, e.timestamp_ms))
            open_agent = None
    return _merge(user), _merge(agent)


def trial_kpis(directory: str | Path) -> dict:
    """All A1 KPIs for one artifact bundle; nulls where evidence is missing."""
    d = Path(directory)
    bus = load_bus_events(d / "bus_events.jsonl")
    audit = load_audit_events(d / "audit_log.jsonl")
    trace = build_trace(bus, audit)

    counts = interruption_counts(bus)
    user_spans, agent_spans = speech_spans(bus)
    speech_ms = _total(user_spans) + _total(agent_spans) - _overlap(user_spans, agent_spans)
    overlap_ms = _overlap(user_spans, agent_spans)

    spoken = [e.text for e in trace.entries if e.kind in ("user", "agent") and e.text]
    words = sum(len(text.split()) for text in spoken)
    fillers = len(FILLER_RE.findall(" ".join(spoken)))

    duration_candidates = [max(e.timestamp_ms for e in bus)] if bus else []
    user_x = read_wav_mono(d / "user.wav")
    agent_x: tuple[np.ndarray, int] | None = None
    for name in ("agent_heard.wav", "agent.wav"):  # heard leg preferred (A1 spec)
        agent_x = read_wav_mono(d / name)
        if agent_x is not None:
            break
    for signal in (user_x, agent_x):
        if signal is not None:
            duration_candidates.append(1000.0 * len(signal[0]) / signal[1])
    duration_ms = max(duration_candidates) if duration_candidates else 0.0

    def ratio(num: float, den: float) -> float | None:
        return num / den if den > 0 else None

    leg_delta = (
        loudness_dbfs(user_x[0]) - loudness_dbfs(agent_x[0])
        if user_x is not None and agent_x is not None
        else None
    )

    # gap_median_ms: median of positive cross-leg floor-change gaps (ms).
    # Null when no complete turn transitions exist in the bundle.
    timing = _extract_timing_values(bus)
    gap_vals = timing["gap_ms"]
    gap_median_ms: float | None = float(np.median(gap_vals)) if gap_vals else None

    return {
        "trial_id": d.name,
        "duration_s": round(duration_ms / 1000.0, 3),
        "words": words,
        "speech_rate_wps": ratio(words, speech_ms / 1000.0),
        "pause_ratio": ratio(max(0.0, duration_ms - speech_ms), duration_ms),
        "filler_density_pct": ratio(100.0 * fillers, words),
        "overlap_pct": ratio(100.0 * overlap_ms, duration_ms),
        "snr_db_user": estimate_snr_db(*user_x) if user_x is not None else None,
        "leg_loudness_delta_db": None if leg_delta is None else round(leg_delta, 3),
        "yields": counts["yields"],
        "caller_barge_ins": counts["caller_barge_ins"],
        "backchannels": counts["backchannels"],
        "interruption_density_per_min": interruption_density(bus, duration_ms),
        "gap_median_ms": round(gap_median_ms, 3) if gap_median_ms is not None else None,
    }


_COLUMNS: list[tuple[str, str, object]] = [
    ("trial", "trial_id", str),
    ("dur_s", "duration_s", lambda v: f"{v:.1f}"),
    ("wps", "speech_rate_wps", lambda v: f"{v:.2f}"),
    ("pause%", "pause_ratio", lambda v: f"{100 * v:.1f}"),
    ("filler%", "filler_density_pct", lambda v: f"{v:.1f}"),
    ("overlap%", "overlap_pct", lambda v: f"{v:.1f}"),
    ("snr_db", "snr_db_user", lambda v: f"{v:.1f}"),
    ("legs_dB", "leg_loudness_delta_db", lambda v: f"{v:+.1f}"),
    ("yield", "yields", str),
    ("barge", "caller_barge_ins", str),
    ("bc", "backchannels", str),
    ("interr/min", "interruption_density_per_min", lambda v: f"{v:.2f}"),
    ("gap_med_ms", "gap_median_ms", lambda v: f"{v:.0f}"),
]


def _fmt(value: object, fmt: object) -> str:
    if value is None:
        return "-"
    return fmt(value) if fmt is not str else str(value)


def render_table(rows: list[dict]) -> str:
    """Fixed-width KPI table; missing evidence prints as '-'."""
    cells = [[_fmt(row.get(key), fmt) for _, key, fmt in _COLUMNS] for row in rows]
    header = [title for title, _, _ in _COLUMNS]
    widths = [
        max(len(header[c]), *(len(r[c]) for r in cells)) if cells else len(header[c])
        for c in range(len(_COLUMNS))
    ]
    line = "  ".join(h.ljust(w) for h, w in zip(header, widths, strict=True))
    body = "\n".join(
        "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in cells
    )
    return "\n".join([line, "-" * len(line), body]) if rows else line


def _render_verdict_table(verdicts: dict[str, str], agg_kpis: dict[str, float | None]) -> str:
    """Plain-text verdict table: metric | aggregate value | verdict."""
    if not verdicts:
        return "(no metrics evaluated)"
    max_len = max(len(k) for k in verdicts)
    lines = []
    for metric, verdict in verdicts.items():
        val = agg_kpis.get(metric)
        val_str = f"{val:.4g}" if val is not None else "null"
        lines.append(f"  {metric:<{max_len}}  {val_str:>12}  {verdict}")
    return "\n".join(lines)


def _is_legacy_bundle(directory: Path) -> bool:
    """Return True if the bundle manifest lacks format_version >= 2.

    A missing, unreadable, or malformed manifest is treated as legacy.
    """
    manifest = directory / "manifest.json"
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        fv = data.get("format_version")
        if fv is None:
            return True
        return int(fv) < 2
    except (FileNotFoundError, json.JSONDecodeError, ValueError, TypeError, OSError):
        return True  # unreadable / missing → assume legacy


def _apply_legacy_skip(
    agg_verdicts: dict[str, str],
    agg_kpis: dict[str, float | None],
    rows: list[dict],
    dirs: list[Path],
) -> dict[str, str]:
    """Replace 'fail' with 'legacy-skip' for acoustic metrics with missing evidence
    in legacy bundles only.

    Honesty rule — 'legacy-skip' is applied iff ALL of the following hold:
    - The metric is in ACOUSTIC_METRICS.
    - The aggregate KPI value is None (all per-trial values were None → no evidence).
    - The verdict is 'fail' (not 'n/a').
    - Every per-trial bundle that yielded None for this metric is a legacy bundle
      (manifest lacks format_version >= 2).

    A non-None out-of-band value always remains 'fail', even for legacy bundles.
    """
    legacy_flags = [_is_legacy_bundle(d) for d in dirs]
    result = dict(agg_verdicts)

    for metric in ACOUSTIC_METRICS:
        if result.get(metric) != "fail":
            continue  # only downgrade 'fail' verdicts
        if agg_kpis.get(metric) is not None:
            # Aggregate is non-None: the failure is from an out-of-band value,
            # not from missing evidence — do NOT downgrade.
            continue
        # Aggregate is None (all per-trial values were None).
        # Downgrade only if every bundle with None for this metric is a legacy bundle.
        has_none_on_non_legacy = any(
            not is_legacy
            for row, is_legacy in zip(rows, legacy_flags, strict=True)
            if row.get(metric) is None
        )
        if not has_none_on_non_legacy:
            result[metric] = "legacy-skip"

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts_dirs", nargs="+", help="trial artifact bundles")
    parser.add_argument("--json", action="store_true", help="dump machine-readable JSON")
    parser.add_argument(
        "--gate",
        choices=["scored", "realism"],
        default=None,
        help=(
            "Evaluate KPIs against the named suite and print a verdict table. "
            "Aggregate rule: median of each metric across all trials, then evaluate. "
            "Exits 1 if any aggregate metric verdict is 'fail', else 0."
        ),
    )
    parser.add_argument(
        "--metrics",
        default=None,
        help=(
            "Comma-separated subset of metric names to include in the gate verdict "
            "(default: all suite metrics).  Does not weaken evaluate() — all bands "
            "are still evaluated; this flag filters which failures trigger exit 1."
        ),
    )
    parser.add_argument(
        "--baseline-allow",
        choices=["legacy"],
        default=None,
        dest="baseline_allow",
        help=(
            "Downgrade acoustic-metric 'fail' verdicts to 'legacy-skip' when the "
            "failure is caused solely by missing evidence (None value) in legacy "
            "bundles (manifest lacks format_version >= 2).  Non-None out-of-band "
            "values always remain 'fail'.  Timing/transcript metrics are not "
            "affected.  'legacy-skip' is displayed in the verdict table, recorded "
            "in JSON, and does NOT trigger exit 1."
        ),
    )
    args = parser.parse_args(argv)

    rows: list[dict] = []
    row_dirs: list[Path] = []  # parallel to rows — tracks which dir each row came from
    # Per-bundle timing value lists, merged AFTER per-bundle extraction to avoid
    # cross-bundle event interleaving that fabricates phantom overlaps/gaps.
    all_timing_vals: dict[str, list[float]] = {"gap_ms": [], "overlap_ms": [], "ipu_ms": []}
    failures: list[str] = []
    for raw_dir in args.artifacts_dirs:
        d = Path(raw_dir)
        try:
            rows.append(trial_kpis(raw_dir))
            row_dirs.append(d)
            if args.gate:
                bundle_bus = load_bus_events(d / "bus_events.jsonl")
                bundle_timing = _extract_timing_values(bundle_bus)
                for k in all_timing_vals:
                    all_timing_vals[k].extend(bundle_timing[k])
        except Exception as exc:  # noqa: BLE001 — one bad bundle must not kill the run
            print(f"error: {raw_dir}: {exc}", file=sys.stderr)
            failures.append(raw_dir)

    # Under --gate, ANY bundle-load failure forces exit 1 (silent partial gates
    # are dishonest — a missing/corrupt bundle could hide a real regression).
    exit_code = 1 if (failures and not rows) or (args.gate and failures) else 0

    gate_output: dict | None = None
    if args.gate and rows:
        metric_subset: set[str] | None = (
            {m.strip() for m in args.metrics.split(",") if m.strip()} if args.metrics else None
        )

        # Aggregate: median of each metric's values across all trials, then evaluate.
        suite = SCORED_SUITE if args.gate == "scored" else REALISM_SUITE
        agg_kpis: dict[str, float | None] = {}
        for band in suite:
            if band.metric in agg_kpis:
                continue
            values = [
                r[band.metric] for r in rows if band.metric in r and r[band.metric] is not None
            ]
            agg_kpis[band.metric] = float(np.median(values)) if values else None

        # Evaluate aggregate medians through the same evaluate() path (not weakened).
        # agg_verdicts always contains ALL suite metrics — never filtered.
        agg_verdicts: dict[str, str] = evaluate(agg_kpis, args.gate)

        # --baseline-allow legacy: downgrade acoustic 'fail' verdicts to 'legacy-skip'
        # when the failure is caused solely by missing evidence in legacy bundles.
        if args.baseline_allow == "legacy":
            agg_verdicts = _apply_legacy_skip(agg_verdicts, agg_kpis, rows, row_dirs)

        # Use gated_verdicts ONLY for the exit-code decision; verdicts reported are always full.
        gated_verdicts = (
            {k: v for k, v in agg_verdicts.items() if k in metric_subset}
            if metric_subset
            else agg_verdicts
        )

        if any(v == "fail" for v in gated_verdicts.values()):
            exit_code = 1

        gate_output = {
            "verdicts": agg_verdicts,  # full suite — never filtered
            "suite": args.gate,
            "histograms": compute_histograms_from_values(all_timing_vals),
            "_agg_kpis": agg_kpis,  # kept internally for table rendering; stripped from JSON
            "_gated_metrics": sorted(metric_subset) if metric_subset else None,
            "_load_failures": failures,  # tracked for JSON disclosure below
        }

    if args.json:
        clean = [
            {
                k: (None if v is None else round(v, 6) if isinstance(v, float) else v)
                for k, v in row.items()
            }
            for row in rows
        ]
        if gate_output:
            payload: object = {
                "kpis": clean,
                "verdicts": gate_output["verdicts"],  # always full suite
                "suite": gate_output["suite"],
                "histograms": gate_output["histograms"],
            }
            gm = gate_output["_gated_metrics"]
            if gm is not None:
                # Disclose that exit-code gate is narrowed to a subset of metrics
                payload["gated_metrics"] = gm  # type: ignore[index]
            lf = gate_output["_load_failures"]
            if lf:
                payload["load_failures"] = lf  # type: ignore[index]
        else:
            payload = clean
        print(json.dumps(payload, indent=2))
    else:
        print(render_table(rows))
        if gate_output:
            gm = gate_output["_gated_metrics"]
            lf = gate_output["_load_failures"]
            if lf:
                print(f"\nFAILURES: {len(lf)} bundle(s) failed to load: {', '.join(lf)}")
            if gm:
                header = (
                    f"=== KPI Gate: {args.gate} [exit-code gate limited to: {', '.join(gm)}] ==="
                )
            else:
                header = f"=== KPI Gate: {args.gate} ==="
            print(f"\n{header}")
            print(_render_verdict_table(gate_output["verdicts"], gate_output["_agg_kpis"]))

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
