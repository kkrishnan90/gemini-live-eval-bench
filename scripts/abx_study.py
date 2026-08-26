"""Blind real-vs-synthetic ABX discrimination harness (realism plan A3).

Two phases, either alone sufficient for a scaffold run:

1. **Human study sheet** — snippets from a ``real/`` and a ``synthetic/``
   directory are shuffled into A/B pairs (seeded), one real + one synthetic
   each with random side assignment, and written as CSV for listeners.
2. **LLM-judge pass** — if ``GOOGLE_CLOUD_PROJECT`` is set and
   ``google.genai`` imports, an LALM judge answers "real human call or
   synthetic?" per snippet; accuracy vs ground truth is reported. This is
   the interim A3 gate: synthetic-vs-real detection ≤65%.

``--mode whole_call`` pairs whole WAV files matched by scenario_class prefix
(filename convention ``<class>__<id>.wav``), normalises both sides to −23 dBFS
and μ-law 8 kHz round-trips them into the study output directory.

Dependencies: repo-existing packages only (stdlib csv/random; numpy + audiobus
guarded to whole-call mode only; google-genai guarded behind the LLM gate).

Usage::

    python scripts/abx_study.py artifacts/real artifacts/synthetic \\
        --out abx_study.csv [--seed 0] [--judge-model gemini-3.7-flash]

    python scripts/abx_study.py artifacts/real artifacts/synthetic \\
        --mode whole_call --out wc_study.csv --out-dir wc_wavs/
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
import wave
from pathlib import Path

# ── Cue taxonomy (whole-call listener sheet) ──────────────────────────────────

CUE_TAGS = (
    "timing",
    "voice-identity",
    "disfluency",
    "scene",
    "channel",
    "reactions",
    "content",
    "other",
)

JUDGE_PROMPT = (
    "Listen to this phone-call snippet. Answer with exactly one word: "
    "REAL if you believe it is a recording of a real human-to-human call, "
    "or SYNTHETIC if you believe it is machine-generated."
)


def collect_snippets(directory: Path) -> list[Path]:
    """Sorted *.wav paths under ``directory`` (recursive, deterministic)."""
    return sorted(p for p in directory.rglob("*.wav") if p.is_file())


def build_pairs(
    real: list[Path], synthetic: list[Path], rng: random.Random
) -> list[dict[str, str]]:
    """Seeded AB pairs: one real + one synthetic snippet, sides shuffled."""
    real_pool, synth_pool = list(real), list(synthetic)
    rng.shuffle(real_pool)
    rng.shuffle(synth_pool)
    pairs: list[dict[str, str]] = []
    for i, (r, s) in enumerate(zip(real_pool, synth_pool, strict=False)):
        real_first = rng.random() < 0.5
        pairs.append(
            {
                "pair_id": f"pair-{i:03d}",
                "file_a": str(r if real_first else s),
                "file_b": str(s if real_first else r),
                "truth_a": "real" if real_first else "synthetic",
                "truth_b": "synthetic" if real_first else "real",
                "listener_answer": "",
            }
        )
    return pairs


def write_study_sheet(pairs: list[dict[str, str]], out_path: Path) -> None:
    fieldnames = ["pair_id", "file_a", "file_b", "listener_answer"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(pairs)
    # Ground-truth key kept separate so the sheet can be handed out blind.
    with out_path.with_suffix(".key.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["pair_id", "truth_a", "truth_b"], extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(pairs)


def _judge_client(project: str):  # type: ignore[no-untyped-def]
    from google.genai import Client  # noqa: PLC0415 — optional dependency

    return Client(vertexai=True, project=project, location="global")


def judge_verdict(client, model: str, snippet: Path) -> str | None:  # type: ignore[no-untyped-def]
    """One LALM verdict: 'real' / 'synthetic', or None on any failure."""
    from google.genai import types  # noqa: PLC0415 — optional dependency

    try:
        response = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=snippet.read_bytes(), mime_type="audio/wav"),
                JUDGE_PROMPT,
            ],
        )
    except Exception:  # noqa: BLE001 — judge failures degrade to None, never crash
        return None
    text = (response.text or "").strip().upper()
    if text.startswith("REAL"):
        return "real"
    if text.startswith("SYNTHETIC"):
        return "synthetic"
    return None


def run_judge_pass(
    pairs: list[dict[str, str]], model: str, project: str
) -> list[dict[str, str]] | None:
    """Fill per-snippet LLM verdicts; returns enriched pairs or None."""
    try:
        client = _judge_client(project)
    except Exception as exc:  # noqa: BLE001
        print(f"judge unavailable ({exc}); skipping LLM pass", file=sys.stderr)
        return None
    enriched = [dict(p) for p in pairs]
    correct = total = 0
    for pair in enriched:
        pair["judge_a"] = judge_verdict(client, model, Path(pair["file_a"])) or ""
        pair["judge_b"] = judge_verdict(client, model, Path(pair["file_b"])) or ""
        for side in ("a", "b"):
            truth, verdict = pair[f"truth_{side}"], pair[f"judge_{side}"]
            if verdict:
                total += 1
                correct += verdict == truth
    if total:
        print(f"LLM judge accuracy: {correct}/{total} = {correct / total:.1%}")
    else:
        print("LLM judge produced no parseable verdicts")
    return enriched


# ── Whole-call mode helpers ───────────────────────────────────────────────────

#: Target RMS for normalisation in int16 linear units (−23 dBFS).
_TARGET_DBFS = -23.0
_TARGET_RMS_INT16 = 32768.0 * 10.0 ** (_TARGET_DBFS / 20.0)


def extract_scenario_class(path: Path) -> str | None:
    """Return the scenario_class prefix from a ``<class>__<id>.wav`` filename.

    Returns ``None`` for filenames not following the convention.
    """
    stem = path.stem
    if "__" in stem:
        return stem.split("__", 1)[0]
    return None


def normalise_and_mlaw_roundtrip(src: Path, dst: Path) -> None:
    """RMS-normalise *src* to −23 dBFS and apply μ-law 8 kHz round-trip → *dst*.

    The μ-law codec round-trip scrubs codec provenance from the file so that
    the encoding origin is not a perceptible tell for listeners. Reuses
    :func:`audiobus.perturb.MuLawStage` (import, not duplicate).

    Output: 16 kHz mono 16-bit PCM WAV.
    """
    import numpy as np
    from audiobus.perturb import MuLawStage, _resample

    with wave.open(str(src), "rb") as w:
        rate = w.getframerate()
        channels = w.getnchannels()
        raw = w.readframes(w.getnframes())

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    # Normalise to target RMS
    current_rms = math.sqrt(float(np.mean(samples**2))) if samples.size else 0.0
    if current_rms > 0:
        samples = samples * (_TARGET_RMS_INT16 / current_rms)
    samples = np.clip(np.rint(samples), -32768, 32767)

    # Resample to 16 kHz for MuLawStage
    if rate != 16000 and samples.size > 0:
        from math import gcd

        g = gcd(int(rate), 16000)
        samples = _resample(samples, 16000 // g, rate // g)
        rate = 16000

    # μ-law round-trip (16 kHz → 8 kHz encode → decode → 16 kHz)
    stage = MuLawStage()
    pcm_bytes = samples.astype(np.int16).tobytes()
    out_bytes = stage.transform(pcm_bytes)

    # Re-normalise after the codec round-trip: resampling and quantisation can
    # shift the RMS by several dB (polyphase lowpass attenuates out-of-band
    # energy in broadband test signals).  A final normalisation step guarantees
    # the output is at exactly −23 dBFS regardless of input spectrum.
    out_samples = np.frombuffer(out_bytes, dtype=np.int16).astype(np.float64)
    post_rms = math.sqrt(float(np.mean(out_samples**2))) if out_samples.size else 0.0
    if post_rms > 0:
        out_samples = np.clip(np.rint(out_samples * (_TARGET_RMS_INT16 / post_rms)), -32768, 32767)

    with wave.open(str(dst), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(out_samples.astype(np.int16).tobytes())


def build_whole_call_pairs(
    real: list[Path],
    synthetic: list[Path],
    rng: random.Random,
    out_dir: Path,
) -> list[dict[str, str]]:
    """Build whole-call ABX pairs matched by ``scenario_class`` filename prefix.

    Files must follow the ``<class>__<id>.wav`` convention.  Files whose class
    has no counterpart on the other side are silently skipped.  Both files of
    each pair are RMS-normalised to −23 dBFS and μ-law 8 kHz round-tripped
    into *out_dir* before the pair record is emitted.
    """
    # Group by scenario class
    real_by_class: dict[str, list[Path]] = {}
    for p in real:
        cls = extract_scenario_class(p)
        if cls is not None:
            real_by_class.setdefault(cls, []).append(p)

    synth_by_class: dict[str, list[Path]] = {}
    for p in synthetic:
        cls = extract_scenario_class(p)
        if cls is not None:
            synth_by_class.setdefault(cls, []).append(p)

    common_classes = sorted(set(real_by_class) & set(synth_by_class))
    pairs: list[dict[str, str]] = []
    pair_idx = 0

    for cls in common_classes:
        r_files = sorted(real_by_class[cls])
        s_files = sorted(synth_by_class[cls])
        # seeded shuffle within class to vary which files are paired
        rng.shuffle(r_files)
        rng.shuffle(s_files)

        for r, s in zip(r_files, s_files, strict=False):
            pid = f"pair-{pair_idx:03d}"

            # Output filenames encode the pair id to avoid collisions
            r_out = out_dir / f"{pid}_real_{r.name}"
            s_out = out_dir / f"{pid}_synth_{s.name}"
            normalise_and_mlaw_roundtrip(r, r_out)
            normalise_and_mlaw_roundtrip(s, s_out)

            real_first = rng.random() < 0.5
            if real_first:
                file_a, file_b = r_out, s_out
                truth_a, truth_b = "real", "synthetic"
            else:
                file_a, file_b = s_out, r_out
                truth_a, truth_b = "synthetic", "real"

            pairs.append(
                {
                    "pair_id": pid,
                    "scenario_class": cls,
                    "file_a": str(file_a),
                    "file_b": str(file_b),
                    "truth_a": truth_a,
                    "truth_b": truth_b,
                    "cue_tag": "",
                    "cue_note": "",
                    "listener_answer": "",
                }
            )
            pair_idx += 1

    return pairs


def write_whole_call_sheet(pairs: list[dict[str, str]], out_path: Path) -> None:
    """Write the whole-call study sheet (listener view) and ground-truth key."""
    sheet_fields = [
        "pair_id",
        "scenario_class",
        "file_a",
        "file_b",
        "cue_tag",
        "cue_note",
        "listener_answer",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sheet_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(pairs)

    key_fields = ["pair_id", "scenario_class", "truth_a", "truth_b"]
    with out_path.with_suffix(".key.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=key_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(pairs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("real_dir", help="directory of real-call wav snippets")
    parser.add_argument("synthetic_dir", help="directory of synthetic wav snippets")
    parser.add_argument("--out", default="abx_study.csv", help="study sheet path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--judge-model", default="gemini-3.7-flash")
    parser.add_argument(
        "--mode",
        choices=["snippet", "whole_call"],
        default="snippet",
        help="pairing mode: 'snippet' (default, back-compat) or 'whole_call'",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="(whole_call mode) directory to write processed WAV pairs into",
    )
    args = parser.parse_args(argv)

    real = collect_snippets(Path(args.real_dir))
    synthetic = collect_snippets(Path(args.synthetic_dir))
    if not real or not synthetic:
        print("error: both dirs must contain at least one .wav", file=sys.stderr)
        return 2

    if args.mode == "whole_call":
        out_dir = Path(args.out_dir) if args.out_dir else Path(args.out).parent / "abx_wavs"
        out_dir.mkdir(parents=True, exist_ok=True)
        pairs = build_whole_call_pairs(real, synthetic, random.Random(args.seed), out_dir)
        write_whole_call_sheet(pairs, Path(args.out))
        print(f"wrote {len(pairs)} whole-call AB pairs to {args.out} (+ ground-truth key)")
        return 0

    pairs = build_pairs(real, synthetic, random.Random(args.seed))
    write_study_sheet(pairs, Path(args.out))
    print(f"wrote {len(pairs)} AB pairs to {args.out} (+ ground-truth key)")

    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if project:
        enriched = run_judge_pass(pairs, args.judge_model, project)
        if enriched is not None:
            judged_path = Path(args.out).with_suffix(".judged.csv")
            with judged_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(enriched[0]))
                writer.writeheader()
                writer.writerows(enriched)
            print(f"wrote judged results to {judged_path}")
    else:
        print("GOOGLE_CLOUD_PROJECT not set; skipping LLM-judge pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
