#!/usr/bin/env python3
"""Automated Audio Forensics & EVA-P Perceptual Realism Audit Tool.

Scans multi-turn conversation WAV files (`agent.wav`, `user.wav`, `mixed.wav`, etc.)
and bus events logs (`bus_events.jsonl` / `audit_log.jsonl`) to detect:
1. Zero-crossing phase discontinuities (transient clicks/pops at frame/splice points).
2. DC offsets (global baseline bias and rolling local baseline drift).
3. Unpadded digital silence blocks (unwindowed 'guillotine' silence cuts).
4. Computes and reports full EVA-P Perceptual Realism scores:
   - ProsodicEntrainmentIndex (PEI)
   - BiologicalAcousticPresence (BAP)
   - MicroTimingNaturalnessScore (MTNS)
   - VocoderArtifactIndex (VAI)
   - Composite EVA_P_Score = 0.25*PEI + 0.25*BAP + 0.25*MTNS + 0.25*(1 - VAI)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from eval_metrics import (
    EVAPScore,
    audit_audio_forensics,
    compute_eva_p,
    detect_dc_offset,
    detect_phase_discontinuities,
    detect_unpadded_silence,
    extract_ftos_from_events,
    load_bus_events,
    read_wav_mono,
)


def audit_trial_directory(
    trial_dir: Path,
    min_score: float = 0.70,
) -> dict[str, Any]:
    """Audit a trial directory containing WAVs and bus_events.jsonl."""
    bus_events_file = trial_dir / "bus_events.jsonl"
    events = load_bus_events(bus_events_file) if bus_events_file.is_file() else []

    ftos = extract_ftos_from_events(events) if events else []

    # Discover WAV files
    wav_files = sorted(trial_dir.glob("*.wav"))
    file_audits: list[dict[str, Any]] = []

    user_pcm: np.ndarray | None = None
    agent_pcm: np.ndarray | None = None
    sample_rate = 16000

    for wf in wav_files:
        loaded = read_wav_mono(wf)
        if loaded is None:
            file_audits.append({"file": wf.name, "error": "unreadable wav"})
            continue
        pcm, sr = loaded
        sample_rate = sr
        if "user" in wf.name.lower():
            user_pcm = pcm
        elif "agent" in wf.name.lower():
            agent_pcm = pcm

        phase_disc = detect_phase_discontinuities(pcm, sr)
        dc_off = detect_dc_offset(pcm, sr)
        silence = detect_unpadded_silence(pcm, sr)

        file_audits.append({
            "file": wf.name,
            "duration_s": round(len(pcm) / sr, 3) if sr > 0 else 0.0,
            "sample_rate": sr,
            "phase_discontinuities": phase_disc,
            "dc_offset": dc_off,
            "unpadded_silence": silence,
            "has_artifacts": bool(
                phase_disc["discontinuity_count"] > 0
                or dc_off["has_dc_offset"]
                or silence["hard_cut_count"] > 0
            ),
        })

    # Evaluate full EVA-P composite suite
    eval_audio = agent_pcm if agent_pcm is not None else user_pcm
    if eval_audio is None and file_audits and wav_files:
        # Fallback to first WAV found
        first_loaded = read_wav_mono(wav_files[0])
        if first_loaded is not None:
            eval_audio, sample_rate = first_loaded

    eva_p = compute_eva_p(
        user_audio=user_pcm,
        agent_audio=agent_pcm if agent_pcm is not None else eval_audio,
        sample_rate=sample_rate,
        bus_events=events,
        fto_values_ms=ftos,
    )

    eva_p_dict = eva_p.to_dict() if isinstance(eva_p, EVAPScore) else {"score": float(eva_p)}
    comp_score = float(eva_p.score if isinstance(eva_p, EVAPScore) else eva_p)

    status = "PASS" if comp_score >= min_score else "FAIL"

    return {
        "trial_dir": str(trial_dir),
        "status": status,
        "eva_p": eva_p_dict,
        "fto_count": len(ftos),
        "files": file_audits,
    }


def format_text_report(audit_report: dict[str, Any]) -> str:
    """Format an audit dictionary into a clean CLI text report."""
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append(f" AUDIO FORENSICS & EVA-P PERCEPTUAL REALISM AUDIT: {audit_report.get('trial_dir', 'Target')}")
    lines.append("=" * 72)

    eva = audit_report.get("eva_p", {})
    score = eva.get("score", 0.0)
    status = audit_report.get("status", "UNKNOWN")
    lines.append(f" Verdict: {status} (EVA-P Composite Score: {score:.4f})")
    lines.append("-" * 72)

    lines.append(" EVA-P METRIC BREAKDOWN:")
    lines.append(f"   • Prosodic Entrainment Index (PEI):      {eva.get('pei', 0.0):.4f}")
    lines.append(f"   • Biological Acoustic Presence (BAP):    {eva.get('bap', 0.0):.4f}")
    lines.append(f"   • Micro-Timing Naturalness Score (MTNS): {eva.get('mtns', 0.0):.4f}")
    lines.append(f"   • Vocoder Artifact Index (VAI):          {eva.get('vai', 0.0):.4f} (Cleanliness: {eva.get('vai_clean', 1.0 - eva.get('vai', 0.0)):.4f})")
    lines.append("-" * 72)

    files = audit_report.get("files", [])
    if files:
        lines.append(" AUDIO FORENSICS INSPECTION PER FILE:")
        for f in files:
            lines.append(f"   [{f.get('file', 'unknown')}] ({f.get('duration_s', 0.0)}s @ {f.get('sample_rate', 0)}Hz):")
            pd = f.get("phase_discontinuities", {})
            dc = f.get("dc_offset", {})
            sil = f.get("unpadded_silence", {})
            lines.append(f"     - Phase Discontinuities: {pd.get('discontinuity_count', 0)} clicks (max jump: {pd.get('max_jump', 0.0):.3f})")
            lines.append(f"     - DC Offset:             {dc.get('mean_dc', 0.0):.5f} ({dc.get('dc_dbfs', -120.0):.1f} dBFS) {'[FLAGGED]' if dc.get('has_dc_offset') else '[OK]'}")
            lines.append(f"     - Unpadded Silence:      {sil.get('silence_block_count', 0)} blocks, {sil.get('hard_cut_count', 0)} hard cuts")
    lines.append("=" * 72)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit conversation WAV files and bus events for forensics defects and EVA-P perceptual realism.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Path(s) to trial directory or WAV file(s).",
    )
    parser.add_argument("--wav", type=Path, default=None, help="Path to single WAV file to inspect.")
    parser.add_argument("--events", type=Path, default=None, help="Path to bus_events.jsonl.")
    parser.add_argument("--json", action="store_true", help="Output results in JSON format.")
    parser.add_argument("--min-score", type=float, default=0.70, help="Minimum EVA-P score to pass (default 0.70).")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any forensics defect or failing EVA-P score is found.")

    args = parser.parse_args()

    targets: list[Path] = list(args.paths)
    if args.wav:
        targets.append(args.wav)

    if not targets:
        # Default to current directory if none specified
        targets = [Path(".")]

    all_reports: list[dict[str, Any]] = []
    has_failure = False

    for target in targets:
        if target.is_dir():
            rep = audit_trial_directory(target, min_score=args.min_score)
            all_reports.append(rep)
            if rep["status"] == "FAIL" or (args.strict and any(f.get("has_artifacts") for f in rep.get("files", []))):
                has_failure = True
        elif target.is_file() and target.suffix.lower() == ".wav":
            events = load_bus_events(args.events) if args.events and args.events.is_file() else None
            rep = audit_audio_forensics(target, bus_events=events)
            rep["file"] = str(target)
            all_reports.append(rep)
            eva_score = rep.get("eva_p", {}).get("score", 0.0)
            if eva_score < args.min_score:
                has_failure = True
        else:
            print(f"Warning: path {target} is neither a directory nor a WAV file.", file=sys.stderr)

    if args.json:
        payload = all_reports[0] if len(all_reports) == 1 else {"trials": all_reports}
        print(json.dumps(payload, indent=2))
    else:
        for rep in all_reports:
            if "trial_dir" in rep:
                print(format_text_report(rep))
            else:
                print(json.dumps(rep, indent=2))

    return 1 if (args.strict and has_failure) else 0


if __name__ == "__main__":
    sys.exit(main())
