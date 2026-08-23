"""Fan out independent Vertex Gemini 3.7 Flash reviews of final playback WAVs."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

MODEL = "gemini-3.7-flash"
PROJECT = "account-pocs"
LOCATION = "global"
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
        "plausible, remains on the intended leg, and does not create unexplained "
        "corruption."
    ),
    "adversarial_holistic": (
        "Try to falsify release readiness: identify any audible reason a skeptical "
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


async def _condition(path: Path) -> str:
    result_text = await asyncio.to_thread(
        (path.parent / "trial_result.json").read_text,
        encoding="utf-8",
    )
    result = json.loads(result_text)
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
            "Do not call such a causally paired cut transport truncation, but WARN/FAIL "
            "naturalness if the frequency or timing feels implausibly mechanical."
        )
    if condition == "bargein-natural-p20":
        return (
            "A low-probability natural barge-in may or may not occur. Any early agent cut "
            "must be explained by audible caller overlap; unrelated truncation is a failure."
        )
    if condition == "echo-handset-28db":
        return (
            "This is an explicit echo/VAD stress condition. Echo may be audible and may "
            "provoke traceable yielding, but unrelated chopped speech or file truncation "
            "is a failure."
        )
    return (
        "This condition degrades the caller channel only. It must not truncate transport, "
        "chop words, create unexplained agent cuts, or switch the ambience on and off "
        "unnaturally."
    )


async def _review_one(
    client: genai.Client,
    semaphore: asyncio.Semaphore,
    wav_path: Path,
    dimension: str,
    instruction: str,
) -> dict[str, Any]:
    condition = await _condition(wav_path)
    prompt = f"""You are an independent release auditor for a voice-to-voice evaluation bench.
Listen to the entire attached final playback recording. The spoken language is primarily Hindi.
Condition: {condition}
Expected semantics: {_expectation(condition)}
Audit dimension: {dimension}
Task: {instruction}

Judge audible playback integrity, not task correctness. Distinguish intended,
causally audible barge-in from accidental transport truncation. Be skeptical
and use approximate timestamps for every issue.
Return JSON only with: verdict (PASS, WARN, or FAIL), confidence (0..1),
intended_effect_present (true/false/null), unintended_truncation (true/false),
issues (array of concise strings with timestamps), rationale (concise string).
PASS means no issue in this dimension; WARN means a real but non-blocking
naturalness concern; FAIL means chopped/truncated/corrupt or release-blocking
playback.
"""
    schema = {
        "type": "OBJECT",
        "properties": {
            "verdict": {"type": "STRING", "enum": ["PASS", "WARN", "FAIL"]},
            "confidence": {"type": "NUMBER"},
            "intended_effect_present": {"type": "BOOLEAN", "nullable": True},
            "unintended_truncation": {"type": "BOOLEAN"},
            "issues": {"type": "ARRAY", "items": {"type": "STRING"}},
            "rationale": {"type": "STRING"},
        },
        "required": [
            "verdict",
            "confidence",
            "unintended_truncation",
            "issues",
            "rationale",
        ],
    }
    wav_bytes = await asyncio.to_thread(wav_path.read_bytes)
    async with semaphore:
        response = await client.aio.models.generate_content(
            model=MODEL,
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
    return {
        "trial_id": wav_path.parent.name,
        "condition": condition,
        "dimension": dimension,
        **parsed,
    }


async def run(root: Path, concurrency: int) -> list[dict[str, Any]]:
    client = genai.Client(vertexai=True, project=PROJECT, location=LOCATION)
    semaphore = asyncio.Semaphore(concurrency)
    wavs = sorted(await asyncio.to_thread(lambda: list(root.glob("*/conversation.wav"))))
    tasks = [
        _review_one(client, semaphore, wav, dimension, instruction)
        for wav in wavs
        for dimension, instruction in DIMENSIONS.items()
    ]
    return await asyncio.gather(*tasks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts_root", type=Path)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    reviews = asyncio.run(run(args.artifacts_root, args.concurrency))
    by_verdict: dict[str, int] = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for review in reviews:
        by_verdict[str(review.get("verdict"))] += 1
    print(
        json.dumps(
            {
                "model": MODEL,
                "vertex": {"project": PROJECT, "location": LOCATION},
                "review_count": len(reviews),
                "verdicts": by_verdict,
                "reviews": reviews,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
