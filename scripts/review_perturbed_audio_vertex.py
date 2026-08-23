"""Persist digest-bound Gemini audio triage as supplemental evidence.

The reviewer is deliberately not an independent release authority: Gemini
reviews Gemini-family audio and therefore emits correlated-family supplemental
evidence only. The CLI is a no-write/no-call dry run unless ``--yes`` is given.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import sys
import wave
from array import array
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

EVIDENCE_CLASS = "correlated_family_supplemental"
SIDECAR_NAME = "conversation.review.json"
DURATION_TOLERANCE_MS = 100.0
MIN_ACTIVE_PEAK_DBFS = -60.0
DIMENSIONS = {
    "completion": (
        "Detect chopped words, cut-off syllables, unfinished final turns, or abrupt "
        "file termination."
    ),
    "seams": (
        "Detect edit seams, duplicated frames, dropouts, discontinuities, bursts, "
        "or stitched-sounding boundaries."
    ),
    "prosody": (
        "Assess caller and agent prosody, pacing, disfluency, and whether the exchange "
        "sounds causally conversational rather than turn-by-turn synthesis."
    ),
    "turn_taking": (
        "Assess gaps, overlap, interruptions, barge-in timing, yielding, and whether "
        "any cut is causally explained by the other speaker."
    ),
    "perturbation": (
        "Assess whether the named caller-channel perturbation is continuous and "
        "plausible, remains on the intended leg, and does not create unexplained corruption."
    ),
    "adversarial_holistic": (
        "Try to falsify perceptual readiness: identify any audible reason a skeptical "
        "listener would call this chopped, truncated, stitched, or fake."
    ),
}
CONDITIONS = {
    "noise-cafe-6db",
    "noise-street-4db",
    "noise-traffic-in-4db",
    "noise-crowd-3db",
    "bargein-natural-p20",
    "echo-handset-28db",
    "noise-cafe-10db",
    "telephony-mulaw",
    "combined-cafe10-mulaw",
    "bargein-p1",
    "noise-traffic-in-10db",
    "noise-crowd-10db",
    "bargein-early",
}


class AudioEvidenceError(ValueError):
    """The artifact bundle cannot support a perceptual review."""


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AudioEvidenceError(f"cannot read {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise AudioEvidenceError(f"{path.name} must contain a JSON object")
    return value


def _event_timestamps(path: Path) -> list[float]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise AudioEvidenceError(f"cannot read {path.name}: {exc}") from exc
    timestamps: list[float] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            timestamp = float(event["timestamp_ms"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise AudioEvidenceError(
                f"{path.name}:{line_number} has no valid timestamp_ms"
            ) from exc
        if not math.isfinite(timestamp):
            raise AudioEvidenceError(f"{path.name}:{line_number} timestamp is not finite")
        timestamps.append(timestamp)
    if not timestamps:
        raise AudioEvidenceError(f"{path.name} contains no timestamped events")
    return timestamps


def _timeline_origin(manifest: dict[str, Any]) -> float:
    channels = manifest.get("channels")
    if not isinstance(channels, dict):
        raise AudioEvidenceError("manifest.json is missing channels")
    for name in ("agent", "user", "agent_heard", "user_dry"):
        channel = channels.get(name)
        if isinstance(channel, dict) and channel.get("timeline_origin_ms") is not None:
            try:
                origin = float(channel["timeline_origin_ms"])
            except (TypeError, ValueError) as exc:
                raise AudioEvidenceError("manifest timeline_origin_ms is invalid") from exc
            if math.isfinite(origin):
                return origin
    raise AudioEvidenceError("manifest.json has no finite timeline_origin_ms")


def physical_preflight(wav_path: Path) -> tuple[dict[str, Any], bytes]:
    """Validate exact WAV bytes and their recorder timeline before model use."""
    try:
        wav_bytes = wav_path.read_bytes()
    except OSError as exc:
        raise AudioEvidenceError(f"cannot read {wav_path.name}: {exc}") from exc
    digest = hashlib.sha256(wav_bytes).hexdigest()
    if not wav_bytes:
        raise AudioEvidenceError("conversation.wav is empty")

    try:
        with wave.open(str(wav_path), "rb") as stream:
            channels = stream.getnchannels()
            sample_width = stream.getsampwidth()
            sample_rate = stream.getframerate()
            frame_count = stream.getnframes()
            compression = stream.getcomptype()
            pcm = stream.readframes(frame_count)
    except (OSError, EOFError, wave.Error) as exc:
        raise AudioEvidenceError(f"conversation.wav is not a valid RIFF/WAV: {exc}") from exc
    if channels not in {1, 2}:
        raise AudioEvidenceError("conversation.wav must be mono or stereo")
    if sample_width != 2 or compression != "NONE":
        raise AudioEvidenceError("conversation.wav must be uncompressed 16-bit PCM")
    if sample_rate <= 0 or frame_count <= 0 or not pcm:
        raise AudioEvidenceError("conversation.wav must have positive duration")
    duration_ms = frame_count * 1000.0 / sample_rate

    samples = array("h")
    samples.frombytes(pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    peak = max((abs(sample) for sample in samples), default=0)
    peak_dbfs = 20.0 * math.log10(peak / 32767.0) if peak else float("-inf")
    if peak_dbfs <= MIN_ACTIVE_PEAK_DBFS:
        raise AudioEvidenceError(
            f"conversation.wav has no active signal above {MIN_ACTIVE_PEAK_DBFS:.0f} dBFS"
        )

    manifest = _read_json_object(wav_path.parent / "manifest.json")
    channel_manifest = manifest.get("channels", {}).get("conversation", {})
    try:
        manifest_duration_ms = float(channel_manifest["duration_ms"])
        close_ms = float(manifest["bus_time_ms_at_close"])
    except (KeyError, TypeError, ValueError) as exc:
        raise AudioEvidenceError(
            "manifest.json lacks a valid conversation duration/close time"
        ) from exc
    origin_ms = _timeline_origin(manifest)
    timeline_duration_ms = close_ms - origin_ms
    if timeline_duration_ms <= 0:
        raise AudioEvidenceError("manifest recorder timeline has non-positive duration")
    if abs(duration_ms - manifest_duration_ms) > DURATION_TOLERANCE_MS:
        raise AudioEvidenceError(
            "conversation.wav duration differs from manifest by more than 100 ms"
        )
    if abs(duration_ms - timeline_duration_ms) > DURATION_TOLERANCE_MS:
        raise AudioEvidenceError(
            "conversation.wav duration differs from the recorder timeline by more than 100 ms"
        )

    timestamps = _event_timestamps(wav_path.parent / "bus_events.jsonl")
    first_event_ms = min(timestamps)
    last_event_ms = max(timestamps)
    if first_event_ms < origin_ms - DURATION_TOLERANCE_MS:
        raise AudioEvidenceError("bus events begin before the recorded audio timeline")
    if last_event_ms > close_ms + DURATION_TOLERANCE_MS:
        raise AudioEvidenceError("bus events extend beyond the recorded audio timeline")

    return (
        {
            "status": "valid",
            "sha256": digest,
            "duration_ms": round(duration_ms, 3),
            "sample_rate_hz": sample_rate,
            "channels": channels,
            "sample_width_bytes": sample_width,
            "peak_dbfs": round(peak_dbfs, 3),
            "manifest_duration_ms": manifest_duration_ms,
            "timeline_origin_ms": origin_ms,
            "bus_time_ms_at_close": close_ms,
            "first_event_ms": first_event_ms,
            "last_event_ms": last_event_ms,
            "duration_tolerance_ms": DURATION_TOLERANCE_MS,
        },
        wav_bytes,
    )


def _condition(path: Path) -> str:
    result_path = path.parent / "trial_result.json"
    if result_path.exists():
        try:
            result = _read_json_object(result_path)
        except AudioEvidenceError:
            result = {}
        value = result.get("perturbation_id") or result.get("condition")
        if value:
            return str(value)
    return next(
        (condition for condition in CONDITIONS if f"-{condition}-" in path.parent.name),
        "unknown",
    )


def _expectation(condition: str) -> str:
    if condition in {"bargein-p1", "bargein-early"}:
        return (
            "This is an intentionally aggressive hard-barge stress profile. Agent speech "
            "may end early only when caller speech audibly overlaps and causes the yield. "
            "Do not call such a causally paired cut transport truncation, but flag unnatural "
            "frequency or mechanical timing."
        )
    if condition == "bargein-natural-p20":
        return (
            "A low-probability natural barge-in may or may not occur. Any early agent cut "
            "must be explained by audible caller overlap; unrelated truncation is a failure."
        )
    if condition == "echo-handset-28db":
        return (
            "This is an explicit echo/VAD stress condition. Echo may be audible and may "
            "provoke traceable yielding, but unrelated chopped speech or truncation is a failure."
        )
    return (
        "This condition degrades the caller channel only. It must not truncate transport, "
        "chop words, create unexplained agent cuts, or switch ambience unnaturally."
    )


def _finding(
    *,
    category: str,
    severity: str,
    description: str,
    dimension: str | None = None,
    timestamp_start_ms: float = 0.0,
    timestamp_end_ms: float = 0.0,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "timestamp_start_ms": timestamp_start_ms,
        "timestamp_end_ms": timestamp_end_ms,
        "category": category,
        "severity": severity,
        "description": description,
    }
    if dimension is not None:
        value["dimension"] = dimension
    return value


def _validate_review_payload(value: dict[str, Any]) -> list[dict[str, Any]]:
    """Defend against malformed model JSON even when SDK schema enforcement drifts."""
    if value.get("verdict") not in {"PASS", "FAIL", "INCONCLUSIVE"}:
        raise AudioEvidenceError("reviewer response has an invalid verdict")
    confidence = value.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        raise AudioEvidenceError("reviewer response has no numeric confidence")
    if not math.isfinite(float(confidence)) or not 0.0 <= float(confidence) <= 1.0:
        raise AudioEvidenceError("reviewer response confidence is outside 0..1")
    findings = value.get("findings")
    if not isinstance(findings, list):
        raise AudioEvidenceError("reviewer response omitted structured findings")
    for index, finding in enumerate(findings):
        if not isinstance(finding, dict):
            raise AudioEvidenceError(f"reviewer finding {index} is not an object")
        required = {
            "timestamp_start_ms",
            "timestamp_end_ms",
            "category",
            "severity",
            "description",
        }
        if set(finding) != required:
            raise AudioEvidenceError(f"reviewer finding {index} violates the strict schema")
        start = finding["timestamp_start_ms"]
        end = finding["timestamp_end_ms"]
        if (
            not isinstance(start, (int, float))
            or isinstance(start, bool)
            or not isinstance(end, (int, float))
            or isinstance(end, bool)
            or not math.isfinite(float(start))
            or not math.isfinite(float(end))
            or float(start) < 0
            or float(end) < float(start)
        ):
            raise AudioEvidenceError(f"reviewer finding {index} has invalid timestamps")
        if finding["severity"] not in {"INFO", "WARNING", "CRITICAL"}:
            raise AudioEvidenceError(f"reviewer finding {index} has invalid severity")
        if not isinstance(finding["category"], str) or not finding["category"]:
            raise AudioEvidenceError(f"reviewer finding {index} has no category")
        if not isinstance(finding["description"], str) or not finding["description"]:
            raise AudioEvidenceError(f"reviewer finding {index} has no description")
    return findings


async def _review_one(
    client: genai.Client,
    semaphore: asyncio.Semaphore,
    *,
    wav_bytes: bytes,
    condition: str,
    dimension: str,
    instruction: str,
    model: str,
) -> dict[str, Any]:
    prompt = f"""You are a same-family supplemental audio critic, not an independent release judge.
Listen to the entire attached final playback recording. The spoken language is primarily Hindi.
Condition: {condition}
Expected semantics: {_expectation(condition)}
Audit dimension: {dimension}
Task: {instruction}

Judge audible playback integrity, not task correctness. Distinguish intended,
causally audible barge-in from accidental transport truncation. Be skeptical.
Return JSON only. Each finding must have timestamp_start_ms, timestamp_end_ms,
category, severity (INFO, WARNING, or CRITICAL), and description. Verdict must
be PASS, FAIL, or INCONCLUSIVE. This output is supplemental evidence and cannot
by itself pass or block a release.
"""
    schema = {
        "type": "OBJECT",
        "properties": {
            "verdict": {"type": "STRING", "enum": ["PASS", "FAIL", "INCONCLUSIVE"]},
            "confidence": {"type": "NUMBER"},
            "intended_effect_present": {"type": "BOOLEAN", "nullable": True},
            "unintended_truncation": {"type": "BOOLEAN"},
            "findings": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "timestamp_start_ms": {"type": "NUMBER"},
                        "timestamp_end_ms": {"type": "NUMBER"},
                        "category": {"type": "STRING"},
                        "severity": {
                            "type": "STRING",
                            "enum": ["INFO", "WARNING", "CRITICAL"],
                        },
                        "description": {"type": "STRING"},
                    },
                    "required": [
                        "timestamp_start_ms",
                        "timestamp_end_ms",
                        "category",
                        "severity",
                        "description",
                    ],
                },
            },
            "rationale": {"type": "STRING"},
        },
        "required": [
            "verdict",
            "confidence",
            "unintended_truncation",
            "findings",
            "rationale",
        ],
    }
    try:
        async with semaphore:
            response = await client.aio.models.generate_content(
                model=model,
                contents=[
                    types.Part(text=prompt),
                    types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                ],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
        parsed = json.loads(response.text or "{}")
        if not isinstance(parsed, dict):
            raise AudioEvidenceError("reviewer response was not a JSON object")
        response_id = getattr(response, "response_id", None)
        if not isinstance(response_id, str) or not response_id:
            raise AudioEvidenceError("reviewer response omitted response_id")
        _validate_review_payload(parsed)
        return {
            "dimension": dimension,
            "model_response_id": response_id,
            "model_version": getattr(response, "model_version", None),
            **parsed,
        }
    except Exception as exc:  # Vertex/parse failures are evidence gaps, never passes.
        return {
            "dimension": dimension,
            "model_response_id": None,
            "model_version": None,
            "verdict": "INCONCLUSIVE",
            "confidence": 0.0,
            "intended_effect_present": None,
            "unintended_truncation": False,
            "findings": [
                _finding(
                    category="reviewer_error",
                    severity="CRITICAL",
                    description=f"{type(exc).__name__}: {exc}",
                    dimension=dimension,
                )
            ],
            "rationale": "No auditable model response was available.",
        }


def _aggregate_verdict(reviews: list[dict[str, Any]]) -> str:
    verdicts = {review.get("verdict") for review in reviews}
    if "INCONCLUSIVE" in verdicts:
        return "INCONCLUSIVE"
    if "FAIL" in verdicts:
        return "FAIL"
    return "PASS"


def _inconclusive_sidecar(
    wav_path: Path,
    *,
    model: str,
    reason: str,
) -> dict[str, Any]:
    try:
        wav_bytes = wav_path.read_bytes()
    except OSError:
        wav_bytes = b""
    duration_ms: float | None = None
    try:
        with wave.open(str(wav_path), "rb") as stream:
            if stream.getframerate() > 0:
                duration_ms = round(stream.getnframes() * 1000.0 / stream.getframerate(), 3)
    except (OSError, EOFError, wave.Error):
        pass
    return {
        "schema_version": 1,
        "trial_id": wav_path.parent.name,
        "condition": _condition(wav_path),
        "target_audio": wav_path.name,
        "target_audio_sha256": hashlib.sha256(wav_bytes).hexdigest(),
        "reviewer_model_id": f"google/{model}",
        "evidence_class": EVIDENCE_CLASS,
        "duration_ms": duration_ms,
        "verdict": "INCONCLUSIVE",
        "findings": [
            _finding(
                category="evidence_integrity",
                severity="CRITICAL",
                description=reason,
            )
        ],
        "physical_preflight": {"status": "invalid", "reason": reason},
        "reviews": [],
    }


def _write_sidecar(path: Path, value: dict[str, Any]) -> None:
    """Create a distinct evidence file and never replace prior evidence."""
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, sort_keys=True)
        output.write("\n")


async def run(
    root: Path,
    *,
    concurrency: int,
    project: str,
    location: str,
    model: str,
    client: genai.Client | None = None,
) -> list[dict[str, Any]]:
    """Review all trial masters and persist one immutable sidecar per WAV."""
    if concurrency < 1:
        raise AudioEvidenceError("concurrency must be at least 1")
    wavs = sorted(await asyncio.to_thread(lambda: list(root.glob("*/conversation.wav"))))
    for wav_path in wavs:
        sidecar = wav_path.parent / SIDECAR_NAME
        if sidecar.exists():
            raise AudioEvidenceError(f"refusing to overwrite existing {sidecar}")

    valid: list[tuple[Path, dict[str, Any], bytes, str]] = []
    results: list[dict[str, Any]] = []
    for wav_path in wavs:
        try:
            physical, wav_bytes = await asyncio.to_thread(physical_preflight, wav_path)
        except AudioEvidenceError as exc:
            sidecar_value = _inconclusive_sidecar(wav_path, model=model, reason=str(exc))
            await asyncio.to_thread(
                _write_sidecar,
                wav_path.parent / SIDECAR_NAME,
                sidecar_value,
            )
            results.append(sidecar_value)
        else:
            valid.append((wav_path, physical, wav_bytes, _condition(wav_path)))

    if not valid:
        return results
    reviewer = client or genai.Client(vertexai=True, project=project, location=location)
    semaphore = asyncio.Semaphore(concurrency)
    for wav_path, physical, wav_bytes, condition in valid:
        reviews = await asyncio.gather(
            *(
                _review_one(
                    reviewer,
                    semaphore,
                    wav_bytes=wav_bytes,
                    condition=condition,
                    dimension=dimension,
                    instruction=instruction,
                    model=model,
                )
                for dimension, instruction in DIMENSIONS.items()
            )
        )
        findings = [
            {**finding, "dimension": review["dimension"]}
            for review in reviews
            for finding in review.get("findings", [])
        ]
        sidecar_value = {
            "schema_version": 1,
            "trial_id": wav_path.parent.name,
            "condition": condition,
            "target_audio": wav_path.name,
            "target_audio_sha256": physical["sha256"],
            "reviewer_model_id": f"google/{model}",
            "reviewer_vertex": {"project": project, "location": location},
            "evidence_class": EVIDENCE_CLASS,
            "duration_ms": physical["duration_ms"],
            "verdict": _aggregate_verdict(reviews),
            "findings": findings,
            "physical_preflight": physical,
            "reviews": reviews,
        }
        await asyncio.to_thread(
            _write_sidecar,
            wav_path.parent / SIDECAR_NAME,
            sidecar_value,
        )
        results.append(sidecar_value)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts_root", type=Path)
    parser.add_argument("--project", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--location", default="global")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--yes",
        action="store_true",
        help="perform Vertex reviews and create sidecars; omitted means dry run",
    )
    args = parser.parse_args()
    wavs = sorted(args.artifacts_root.glob("*/conversation.wav"))
    if not args.yes:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "reviewer_model_id": f"google/{args.model}",
                    "evidence_class": EVIDENCE_CLASS,
                    "targets": [
                        {
                            "audio": str(wav),
                            "sidecar": str(wav.parent / SIDECAR_NAME),
                        }
                        for wav in wavs
                    ],
                },
                indent=2,
            )
        )
        return
    try:
        reviews = asyncio.run(
            run(
                args.artifacts_root,
                concurrency=args.concurrency,
                project=args.project,
                location=args.location,
                model=args.model,
            )
        )
    except AudioEvidenceError as exc:
        raise SystemExit(f"AUDIO REVIEW REFUSED: {exc}") from exc
    by_verdict = {verdict: 0 for verdict in ("PASS", "FAIL", "INCONCLUSIVE")}
    for review in reviews:
        by_verdict[review["verdict"]] += 1
    print(
        json.dumps(
            {
                "dry_run": False,
                "reviewer_model_id": f"google/{args.model}",
                "evidence_class": EVIDENCE_CLASS,
                "review_count": len(reviews),
                "verdicts": by_verdict,
                "sidecars": [
                    str(args.artifacts_root / review["trial_id"] / SIDECAR_NAME)
                    for review in reviews
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
