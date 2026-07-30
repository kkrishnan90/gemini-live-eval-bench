"""STT Word Error Rate diagnostic (spec §9.7).

Independent Chirp ASR of the agent WAV vs the model's own
``output_transcription`` — a drift detector for the transcript that feeds
four judges. Three layers:

* :func:`wer` — pure word-level Levenshtein WER with standard normalization
  (lowercase, punctuation stripped, whitespace collapsed; apostrophes kept
  inside words so "I've" ≠ "I have" but "I've." == "i've").
* :func:`transcript_divergence` — per-agent-turn comparison of an
  independent ASR transcript list against the trace's output transcriptions;
  aggregate WER + flagged turns.
* :func:`stt_transcribe_wav` — the Cloud STT v2 batch call (model
  ``chirp_3``, fallback ``long``), the only I/O in this module; imported
  lazily so unit tests never touch GCP.

WER conventions: reference is the *independent ASR* text; WER = edit
distance / reference word count; empty reference → 0.0 if the hypothesis is
also empty, else ``inf``.
"""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path
from typing import Any

from .trace import Trace

__all__ = ["normalize_words", "stt_transcribe_wav", "transcript_divergence", "wer"]

_PUNCT = re.compile(r"[^\w\s']")


def normalize_words(text: str) -> list[str]:
    """Lowercase, strip punctuation (apostrophes kept in-word), split on whitespace."""
    cleaned = _PUNCT.sub(" ", text.lower())
    return [w for w in (tok.strip("'_") for tok in cleaned.split()) if w]


def _word_distance(ref: list[str], hyp: list[str]) -> int:
    """Word-level Levenshtein distance (substitution/insertion/deletion cost 1)."""
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        curr = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            curr[j] = min(
                prev[j] + 1,  # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + (r != h),  # substitution / match
            )
        prev = curr
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    """Word Error Rate of ``hyp`` against ``ref`` after standard normalization."""
    ref_words = normalize_words(ref)
    hyp_words = normalize_words(hyp)
    if not ref_words:
        return 0.0 if not hyp_words else float("inf")
    return _word_distance(ref_words, hyp_words) / len(ref_words)


def transcript_divergence(
    trace: Trace,
    reference_texts: list[str],
    *,
    flag_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compare independent ASR (``reference_texts``, one per agent turn, in
    order) against the trace's ``output_transcription`` per agent turn.

    Aggregate WER pools edit distances over pooled reference words (so short
    turns don't dominate). Turns with per-turn WER ≥ ``flag_threshold`` are
    flagged. Surplus entries on either side are counted, never fabricated.
    """
    hyp_turns = [(t.index, t.agent_text) for t in trace.turns if t.agent_text]
    per_turn: list[dict[str, Any]] = []
    flagged: list[int] = []
    total_distance = 0
    total_ref_words = 0
    for ref_text, (index, hyp_text) in zip(reference_texts, hyp_turns, strict=False):
        ref_words = normalize_words(ref_text)
        hyp_words = normalize_words(hyp_text)
        distance = _word_distance(ref_words, hyp_words)
        total_distance += distance
        total_ref_words += len(ref_words)
        turn_wer = (
            distance / len(ref_words) if ref_words else (0.0 if not hyp_words else float("inf"))
        )
        per_turn.append({"index": index, "wer": turn_wer})
        if turn_wer >= flag_threshold:
            flagged.append(index)

    if not per_turn:
        aggregate: float | None = None
    elif total_ref_words:
        aggregate = total_distance / total_ref_words
    else:
        aggregate = 0.0 if total_distance == 0 else float("inf")

    return {
        "wer": aggregate,
        "flagged_turns": flagged,
        "per_turn": per_turn,
        "unpaired_reference": max(0, len(reference_texts) - len(hyp_turns)),
        "unpaired_agent_turns": max(0, len(hyp_turns) - len(reference_texts)),
    }


async def stt_transcribe_wav(
    path: str | Path,
    *,
    client: Any,
    recognizer: str | None = None,
    language_codes: tuple[str, ...] = ("en-US",),
) -> list[str]:
    """Transcribe a WAV with Cloud STT v2 (``chirp_3``, fallback ``long``).

    ``client`` is a ``google.cloud.speech_v2.SpeechAsyncClient``. When
    ``recognizer`` is omitted it defaults to the ad-hoc ``_`` recognizer of
    ``GOOGLE_CLOUD_PROJECT``. Returns one transcript string per result
    (top alternative), in order.
    """
    from google.cloud.speech_v2.types import cloud_speech  # lazy: GCP-only dependency path

    if recognizer is None:
        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise ValueError("recognizer not given and GOOGLE_CLOUD_PROJECT unset")
        recognizer = f"projects/{project}/locations/global/recognizers/_"

    content = await asyncio.to_thread(Path(path).read_bytes)
    last_error: Exception | None = None
    for model in ("chirp_3", "long"):
        config = cloud_speech.RecognitionConfig(
            auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
            language_codes=list(language_codes),
            model=model,
        )
        request = cloud_speech.RecognizeRequest(
            recognizer=recognizer, config=config, content=content
        )
        try:
            response = await client.recognize(request=request)
        except Exception as exc:  # noqa: BLE001 - fall back from chirp_3 to long
            last_error = exc
            continue
        return [r.alternatives[0].transcript for r in response.results if r.alternatives]
    raise RuntimeError(f"Cloud STT v2 failed for both chirp_3 and long: {last_error}")
