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
    build_trace,
    interruption_counts,
    interruption_density,
    load_audit_events,
    load_bus_events,
)

# Filler family: stretched um/uh/erm tokens only ("hmm" is often lexical).
FILLER_RE = re.compile(r"\b(?:u+m+|u+h+|e+r+m+)\b", re.IGNORECASE)

FRAME_MS = 30.0  # RMS frame for acoustic KPIs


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("artifacts_dirs", nargs="+", help="trial artifact bundles")
    parser.add_argument("--json", action="store_true", help="dump machine-readable JSON")
    args = parser.parse_args(argv)

    rows: list[dict] = []
    failures = 0
    for raw_dir in args.artifacts_dirs:
        try:
            rows.append(trial_kpis(raw_dir))
        except Exception as exc:  # noqa: BLE001 — one bad bundle must not kill the run
            print(f"error: {raw_dir}: {exc}", file=sys.stderr)
            failures += 1

    if args.json:
        clean = [
            {
                k: (None if v is None else round(v, 6) if isinstance(v, float) else v)
                for k, v in row.items()
            }
            for row in rows
        ]
        print(json.dumps(clean, indent=2))
    else:
        print(render_table(rows))
    return 1 if failures and not rows else 0


if __name__ == "__main__":
    sys.exit(main())
