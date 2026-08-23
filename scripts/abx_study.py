"""Blind real-vs-synthetic ABX discrimination harness (realism plan A3).

Two phases, either alone sufficient for a scaffold run:

1. **Human study sheet** — snippets from a ``real/`` and a ``synthetic/``
   directory are shuffled into A/B pairs (seeded), one real + one synthetic
   each with random side assignment, and written as CSV for listeners.
2. **LLM-judge pass** — if ``GOOGLE_CLOUD_PROJECT`` is set and
   ``google.genai`` imports, an LALM judge answers "real human call or
   synthetic?" per snippet; accuracy vs ground truth is reported. This is
   the interim A3 gate: synthetic-vs-real detection ≤65%.

Dependencies: repo-existing packages only (numpy-free; stdlib csv/random;
google-genai guarded behind the gate above).

Usage::

    python scripts/abx_study.py artifacts/real artifacts/synthetic \
        --out abx_study.csv [--seed 0] [--judge-model gemini-3.5-flash]
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from pathlib import Path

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("real_dir", help="directory of real-call wav snippets")
    parser.add_argument("synthetic_dir", help="directory of synthetic wav snippets")
    parser.add_argument("--out", default="abx_study.csv", help="study sheet path")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--judge-model", default="gemini-3.5-flash")
    args = parser.parse_args(argv)

    real = collect_snippets(Path(args.real_dir))
    synthetic = collect_snippets(Path(args.synthetic_dir))
    if not real or not synthetic:
        print("error: both dirs must contain at least one .wav", file=sys.stderr)
        return 2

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
