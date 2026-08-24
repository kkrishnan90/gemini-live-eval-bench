"""Corpus KPI extraction over dual-channel reference WAVs (realism plan, Task 11).

Processes a directory of dual-channel (stereo) reference WAVs recorded via
Twilio Elastic SIP or similar.  Channel 0 = user leg, channel 1 = agent leg.

Acoustic KPIs reuse functions from ``scripts/realism_kpis.py``:
- ``loudness_dbfs``, ``frame_rms``, ``estimate_snr_db``

KPIs that require bus events (speech spans, pause/overlap/filler/interruption/
gap timing) are emitted as ``null`` — no bus events exist for raw reference calls.

Outputs:
1. Aggregate KPI table as JSON (``--json <path>`` or stdout).
2. Printed proposed ``TargetBand`` patch (human-applied — this script NEVER
   edits ``realism_targets.py``).

Usage::

    python scripts/corpus_kpis.py path/to/corpus/ --json kpis.json
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np

# Reuse acoustic KPI helpers from realism_kpis (import, no re-implementation).
from scripts.realism_kpis import estimate_snr_db, frame_rms, loudness_dbfs  # noqa: F401

# Fields emitted as null (require bus events from a live trial).
_BUS_EVENT_FIELDS = (
    "speech_rate_wps",
    "pause_ratio",
    "filler_density_pct",
    "overlap_pct",
    "interruption_density_per_min",
    "gap_median_ms",
    "yields",
    "caller_barge_ins",
    "backchannels",
)


def read_stereo_channels(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Read a 2-channel PCM WAV → (user_ch, agent_ch, rate) in float64 [-1, 1].

    Returns ``None`` if the file is unreadable, not stereo, or not 16-bit PCM.
    If the file has only 1 channel, both returned arrays are identical (mono
    fallback) — caller should filter these out or handle appropriately.
    """
    try:
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2:
                return None
            channels = w.getnchannels()
            rate = w.getframerate()
            raw = w.readframes(w.getnframes())
    except (wave.Error, EOFError, FileNotFoundError, OSError):
        return None

    x = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    if channels == 1:
        ch0 = x / 32768.0
        return ch0, ch0, rate
    if channels != 2:
        return None
    interleaved = x.reshape(-1, 2)
    return interleaved[:, 0] / 32768.0, interleaved[:, 1] / 32768.0, rate


def wav_kpis(path: Path) -> dict[str, Any]:
    """Acoustic KPIs for one dual-channel reference WAV.

    Emits ``null`` for all KPIs requiring bus events.
    """
    result: dict[str, Any] = {"file": path.name}

    # Bus-event-dependent KPIs → null
    for field in _BUS_EVENT_FIELDS:
        result[field] = None

    channels = read_stereo_channels(path)
    if channels is None:
        result["leg_loudness_delta_db"] = None
        result["snr_db_user"] = None
        result["error"] = "unreadable or not 2-ch 16-bit WAV"
        return result

    user_ch, agent_ch, rate = channels

    # Acoustic KPIs — reuse functions from realism_kpis
    user_dbfs = loudness_dbfs(user_ch)
    agent_dbfs = loudness_dbfs(agent_ch)
    result["leg_loudness_delta_db"] = round(user_dbfs - agent_dbfs, 3)
    result["snr_db_user"] = estimate_snr_db(user_ch, rate)

    return result


def aggregate_kpis(all_kpis: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute median of each numeric KPI across all files.

    Fields that are ``null`` in all files stay ``null`` in the aggregate.
    """
    if not all_kpis:
        return {}

    numeric_fields = [
        k for k in all_kpis[0] if k not in ("file", "error") and k not in _BUS_EVENT_FIELDS
    ]
    result: dict[str, Any] = {}

    for field in _BUS_EVENT_FIELDS:
        result[field] = None  # always null (no bus events)

    for field in numeric_fields:
        values = [r[field] for r in all_kpis if r.get(field) is not None]
        result[field] = float(np.median(values)) if values else None

    return result


def _proposed_patch_lines(agg: dict[str, Any]) -> list[str]:
    """Generate proposed TargetBand(...) patch lines from aggregate KPIs.

    These are informational only — NEVER applied automatically.
    """
    lines = [
        "# Proposed TargetBand patch from corpus_kpis.py — apply manually after review.",
        "# Values are corpus medians; adjust lo/hi with ±10–20% margin before committing.",
        "#",
    ]

    def _band(metric: str, val: float | None, unit: str, note: str = "") -> str:
        if val is None:
            return f"# {metric}: null (no corpus data){note}"
        lo = round(val * 0.85, 3)
        hi = round(val * 1.15, 3)
        return (
            f'    TargetBand(metric="{metric}", lo={lo}, hi={hi}, unit="{unit}", '
            f'source="corpus_kpis v1 median±15%", applies_to="realism"),'
            f"  # median={val:.3g}{note}"
        )

    lines.append(_band("leg_loudness_delta_db", agg.get("leg_loudness_delta_db"), "dB"))
    lines.append(_band("snr_db_user", agg.get("snr_db_user"), "dB", " — scene-relative"))
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus_dir", help="directory of dual-channel reference WAVs")
    parser.add_argument("--json", metavar="PATH", default=None, help="write JSON output to PATH")
    args = parser.parse_args(argv)

    corpus_dir = Path(args.corpus_dir)
    wav_files = sorted(corpus_dir.rglob("*.wav"))

    if not wav_files:
        print(f"error: no .wav files found in {corpus_dir}", file=sys.stderr)
        return 1

    per_file: list[dict[str, Any]] = []
    for wav in wav_files:
        kpis = wav_kpis(wav)
        per_file.append(kpis)
        if "error" in kpis:
            print(f"warning: {wav.name}: {kpis['error']}", file=sys.stderr)

    valid = [r for r in per_file if "error" not in r]
    if not valid:
        print("error: no valid dual-channel WAVs found", file=sys.stderr)
        return 1

    agg = aggregate_kpis(valid)
    patch_lines = _proposed_patch_lines(agg)

    payload = {
        "corpus_dir": str(corpus_dir),
        "n_files": len(wav_files),
        "n_valid": len(valid),
        "aggregate_kpis": agg,
        "per_file_kpis": per_file,
        "proposed_patch": patch_lines,
    }

    if args.json:
        out_path = Path(args.json)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote KPI JSON to {out_path}")
    else:
        print(json.dumps(payload, indent=2))

    # Print proposed patch to stdout for human review
    print("\n# === Proposed TargetBand patch (human-applied, not auto-committed) ===")
    for line in patch_lines:
        print(line)

    return 0


if __name__ == "__main__":
    sys.exit(main())
