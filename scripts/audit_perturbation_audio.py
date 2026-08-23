"""Deterministic integrity audit for downloaded perturbation trial artifacts.

The script prints one JSON document. It never changes artifacts. A trial only
passes ``hard_invariants`` when its recording and event log are internally
consistent; perceptual naturalness is deliberately left to the independent
Vertex audio reviewer.
"""

from __future__ import annotations

import argparse
import json
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HARD_BARGE = {"bargein-p1", "bargein-early"}
OPTIONAL_INTERRUPTION = {"bargein-natural-p20", "echo-handset-28db"}
USER_EVENT_PAD_MS = 1000.0
MIN_USER_ENERGY_IN_EVENT_WINDOWS = 0.90


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _events(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _wav_stats(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        frames = wav.getnframes()
        payload = wav.readframes(frames)
    if width != 2:
        raise ValueError(f"{path}: expected PCM16 WAV, got sample width {width}")
    pcm = np.frombuffer(payload, dtype="<i2").astype(np.float64)
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    duration_ms = frames / rate * 1000.0
    tail_frames = min(len(pcm), max(1, round(rate * 0.05)))
    tail = pcm[-tail_frames:] if len(pcm) else np.zeros(1)
    rms = float(np.sqrt(np.mean(pcm * pcm))) if len(pcm) else 0.0
    tail_rms = float(np.sqrt(np.mean(tail * tail)))
    jumps = np.abs(np.diff(pcm)) if len(pcm) > 1 else np.zeros(1)
    return {
        "sample_rate": rate,
        "channels": channels,
        "frames": frames,
        "duration_ms": duration_ms,
        "rms": rms,
        "tail_50ms_rms": tail_rms,
        "tail_to_overall_rms": tail_rms / rms if rms else 0.0,
        "final_sample_abs": float(abs(pcm[-1])) if len(pcm) else 0.0,
        "max_adjacent_jump": float(jumps.max(initial=0.0)),
        "clipped_samples": int(np.count_nonzero(np.abs(pcm) >= 32767)),
    }


def _user_energy_coverage(
    path: Path,
    events: list[dict[str, Any]],
    *,
    timeline_origin_ms: float = 0.0,
) -> float:
    """Fraction of dry caller energy located inside logged speech windows.

    A generous one-second margin tolerates acoustic lead/trail and timestamp
    rounding. A materially lower ratio means the append-only mic waveform has
    drifted away from its event clock—the defect that makes a clean master
    sound as if the caller chopped across an agent turn.
    """
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(
            np.float64
        )
    if not len(samples):
        return 1.0
    starts = {
        event.get("turn_index"): float(event["timestamp_ms"])
        for event in events
        if event.get("type") == "user_speech_start"
    }
    ends = {
        event.get("turn_index"): float(event["timestamp_ms"])
        for event in events
        if event.get("type") == "user_speech_end"
    }
    mask = np.zeros(len(samples), dtype=bool)
    for turn_index, start_ms in starts.items():
        if turn_index not in ends:
            continue
        lo = max(
            0,
            round(
                (start_ms - timeline_origin_ms - USER_EVENT_PAD_MS) * rate / 1000.0
            ),
        )
        hi = min(
            len(samples),
            round(
                (ends[turn_index] - timeline_origin_ms + USER_EVENT_PAD_MS)
                * rate
                / 1000.0
            ),
        )
        mask[lo:hi] = True
    energy = samples * samples
    total = float(energy.sum())
    return float(energy[mask].sum()) / total if total else 1.0


def _condition(trial_dir: Path, trial_result: dict[str, Any]) -> str:
    value = trial_result.get("perturbation_id") or trial_result.get("condition")
    if value:
        return str(value)
    name = trial_dir.name
    for candidate in HARD_BARGE | OPTIONAL_INTERRUPTION:
        if f"-{candidate}-" in name:
            return candidate
    return next(
        (
            token
            for token in (
                "noise-cafe-6db",
                "noise-street-4db",
                "noise-traffic-in-4db",
                "noise-crowd-3db",
                "noise-cafe-10db",
                "telephony-mulaw",
                "combined-cafe10-mulaw",
                "noise-traffic-in-10db",
                "noise-crowd-10db",
            )
            if f"-{token}-" in name
        ),
        "unknown",
    )


def audit_trial(trial_dir: Path) -> dict[str, Any]:
    manifest = _json(trial_dir / "manifest.json")
    trial_result = _json(trial_dir / "trial_result.json")
    gate = _json(trial_dir / "gate_report.json")
    events = _events(trial_dir / "bus_events.jsonl")
    condition = _condition(trial_dir, trial_result)
    counts = Counter(str(event.get("type")) for event in events)
    user_ends = [event for event in events if event.get("type") == "user_speech_end"]
    agent_ends = [event for event in events if event.get("type") == "agent_speech_end"]
    interruptions = [event for event in events if event.get("type") == "interrupted"]
    triggers = [event for event in events if event.get("type") == "simulator_barge_in_trigger"]
    underruns = [event for event in events if event.get("type") == "underrun"]
    wavs = {
        name: _wav_stats(trial_dir / filename)
        for name, filename in {
            "conversation": "conversation.wav",
            "user": "user.wav",
            "user_dry": "user_dry.wav",
            "agent": "agent.wav",
            "agent_heard": "agent_heard.wav",
        }.items()
    }
    durations = [stats["duration_ms"] for stats in wavs.values()]
    duration_spread_ms = max(durations) - min(durations)
    sample_tolerance_ms = 1000.0 / max(stats["sample_rate"] for stats in wavs.values())
    timeline_origin_ms = float(
        manifest.get("channels", {}).get("user_dry", {}).get("timeline_origin_ms", 0.0)
        or 0.0
    )
    user_energy_coverage = _user_energy_coverage(
        trial_dir / "user_dry.wav",
        events,
        timeline_origin_ms=timeline_origin_ms,
    )

    errors: list[str] = []
    if gate.get("verdict") != "score":
        errors.append("gate did not score")
    if trial_result.get("end_reason") not in {"goal_resolved", "cannot_fulfill"}:
        errors.append(f"unexpected end_reason={trial_result.get('end_reason')}")
    if counts["user_speech_start"] != counts["user_speech_end"]:
        errors.append("unbalanced user speech boundaries")
    if counts["agent_speech_start"] != len(agent_ends) + len(interruptions):
        errors.append("unbalanced agent speech boundaries")
    if any(float(event.get("underrun_ms", 0.0) or 0.0) > 0 for event in user_ends):
        errors.append("caller uplink underrun")
    if underruns or any(float(event.get("starved_ms", 0.0) or 0.0) > 0 for event in agent_ends):
        errors.append("agent playout starvation/underrun")
    if duration_spread_ms > sample_tolerance_ms + 1e-6:
        errors.append("recording channel durations are not sample-aligned")
    if user_energy_coverage < MIN_USER_ENERGY_IN_EVENT_WINDOWS:
        errors.append(
            "caller waveform drifted from logged speech windows "
            f"({user_energy_coverage:.3f} energy coverage)"
        )
    if condition in HARD_BARGE and not interruptions:
        errors.append("hard barge profile produced no interruption")
    if condition not in HARD_BARGE | OPTIONAL_INTERRUPTION and interruptions:
        errors.append("unexpected interruption in non-barge perturbation")
    if triggers and len(triggers) != len(interruptions):
        errors.append("barge triggers do not pair one-to-one with interruptions")
    if interruptions and condition not in HARD_BARGE | OPTIONAL_INTERRUPTION:
        errors.append("interruption lacks an interruption-capable condition")
    if condition in HARD_BARGE | {"bargein-natural-p20"}:
        agent_starts = [
            float(event["timestamp_ms"])
            for event in events
            if event.get("type") == "agent_speech_start"
        ]
        user_starts = [
            float(event["timestamp_ms"])
            for event in events
            if event.get("type") == "user_speech_start"
        ]
        causal_interruptions = 0
        for interruption in interruptions:
            end = float(interruption["timestamp_ms"])
            starts_before = [start for start in agent_starts if start <= end]
            if not starts_before:
                continue
            agent_start = starts_before[-1]
            if any(agent_start <= user_start <= end for user_start in user_starts):
                causal_interruptions += 1
        if causal_interruptions != len(interruptions):
            errors.append("one or more barge interruptions preceded audible caller onset")
    else:
        causal_interruptions = None

    return {
        "trial_id": trial_dir.name,
        "condition": condition,
        "hard_invariants": "PASS" if not errors else "FAIL",
        "errors": errors,
        "gate": gate.get("verdict"),
        "end_reason": trial_result.get("end_reason"),
        "event_counts": dict(sorted(counts.items())),
        "caller_underrun_ms": sum(float(e.get("underrun_ms", 0.0) or 0.0) for e in user_ends),
        "agent_starved_ms": sum(float(e.get("starved_ms", 0.0) or 0.0) for e in agent_ends),
        "barge_triggers": len(triggers),
        "interruptions": len(interruptions),
        "causal_interruptions": causal_interruptions,
        "duration_spread_ms": duration_spread_ms,
        "user_energy_in_event_windows": user_energy_coverage,
        "wavs": wavs,
        "manifest_format": manifest.get("format_version"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts_root", type=Path)
    args = parser.parse_args()
    trials = [
        audit_trial(path)
        for path in sorted(args.artifacts_root.iterdir())
        if path.is_dir() and (path / "manifest.json").exists()
    ]
    result = {
        "trials": trials,
        "summary": {
            "count": len(trials),
            "passed": sum(t["hard_invariants"] == "PASS" for t in trials),
            "failed": sum(t["hard_invariants"] == "FAIL" for t in trials),
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
