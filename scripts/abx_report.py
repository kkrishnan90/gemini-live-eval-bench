"""ABX study results report with enforcing discrimination-rate gate (realism A3).

Reads a completed study sheet CSV and its ground-truth key CSV, computes the
listener discrimination rate with a 95% Wilson confidence interval, prints a
per-cue histogram, and enforces an upper-bound gate (default 0.65).

Exits 1 if discrimination rate > ``--max-rate``; exits 0 if at-or-below.

Wilson interval formula (z=1.96)::

    p̂ ± z √(p̂(1−p̂)/n + z²/4n²)
    ─────────────────────────────
           1 + z²/n

Pure stdlib — no numpy, no third-party dependencies.

Cue-tag values are validated against the ``CUE_TAGS`` tuple imported from
``abx_study``; unknown tags emit a warning line (not a crash).

Usage::

    python scripts/abx_report.py study.csv study.key.csv [--max-rate 0.65]
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """95% Wilson confidence interval for a proportion.

    Args:
        k: number of successes
        n: number of trials
        z: z-score (default 1.96 for 95% CI)

    Returns:
        ``(lo, p_hat, hi)`` — lower bound, observed proportion, upper bound.
        All values are clamped to [0, 1].

    Formula::

        p̂ ± z √(p̂(1−p̂)/n + z²/4n²)
        ─────────────────────────────
               1 + z²/n
    """
    if n == 0:
        return 0.0, 0.0, 1.0
    p_hat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    margin = z * math.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n)) / denom
    return max(0.0, center - margin), p_hat, min(1.0, center + margin)


def _load_sheet(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_key(path: Path) -> dict[str, dict[str, str]]:
    """Return {pair_id: {truth_a, truth_b}} from the key CSV."""
    result: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            result[row["pair_id"]] = {"truth_a": row["truth_a"], "truth_b": row["truth_b"]}
    return result


def _is_correct(row: dict[str, str], key: dict[str, dict[str, str]]) -> bool | None:
    """True if the listener answer identifies the real file; None if unknown/blank."""
    pair_id = row.get("pair_id", "")
    answer = (row.get("listener_answer") or "").strip().lower()
    if answer not in ("a", "b") or pair_id not in key:
        return None
    truth = key[pair_id]
    # Correct means the listener picked the side that is "real"
    if answer == "a":
        return truth["truth_a"] == "real"
    return truth["truth_b"] == "real"


def _per_cue_histogram(rows: list[dict[str, str]]) -> dict[str, int]:
    """Count rows per non-blank cue_tag value."""
    counts: dict[str, int] = {}
    for row in rows:
        tag = (row.get("cue_tag") or "").strip()
        if tag:
            counts[tag] = counts.get(tag, 0) + 1
    return dict(sorted(counts.items()))


def _validate_cue_tags(rows: list[dict[str, str]], valid_tags: tuple[str, ...]) -> list[str]:
    """Return list of invalid cue_tag values found in the sheet (deduplicated)."""
    invalid: list[str] = []
    seen: set[str] = set()
    for row in rows:
        tag = (row.get("cue_tag") or "").strip()
        if tag and tag not in valid_tags and tag not in seen:
            invalid.append(tag)
            seen.add(tag)
    return invalid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sheet", help="completed study sheet CSV path")
    parser.add_argument("key", help="ground-truth key CSV path")
    parser.add_argument(
        "--max-rate",
        type=float,
        default=0.65,
        dest="max_rate",
        help="discrimination rate gate: exit 1 if rate > this value (default: 0.65)",
    )
    args = parser.parse_args(argv)

    sheet_path = Path(args.sheet)
    key_path = Path(args.key)

    rows = _load_sheet(sheet_path)
    key = _load_key(key_path)

    # Import CUE_TAGS for validation (abx_study is in the same scripts namespace)
    try:
        from scripts.abx_study import CUE_TAGS  # noqa: PLC0415
    except ImportError:
        # Fallback: try direct import if run as a script
        import importlib.util
        import os

        study_path = os.path.join(os.path.dirname(__file__), "abx_study.py")
        spec = importlib.util.spec_from_file_location("abx_study", study_path)
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        CUE_TAGS = mod.CUE_TAGS  # type: ignore[assignment]

    # Validate cue_tag values — warning, not crash
    invalid_tags = _validate_cue_tags(rows, CUE_TAGS)
    if invalid_tags:
        print(
            f"WARNING: invalid cue_tag values found: {invalid_tags!r} (valid: {list(CUE_TAGS)!r})",
            file=sys.stderr,
        )

    # Compute discrimination rate
    correct = total = 0
    for row in rows:
        result = _is_correct(row, key)
        if result is not None:
            total += 1
            if result:
                correct += 1

    lo, p_hat, hi = wilson_interval(correct, total)

    print(f"Discrimination rate: {correct}/{total} = {p_hat:.1%}")
    print(f"95% Wilson CI: [{lo:.3f}, {hi:.3f}]")
    print(f"Gate threshold (--max-rate): {args.max_rate:.2f}")

    # Per-cue histogram (if cue_tag column present)
    cue_hist = _per_cue_histogram(rows)
    if cue_hist:
        print("\nPer-cue tag counts:")
        for tag, count in cue_hist.items():
            print(f"  {tag}: {count}")

    # Enforcing gate
    if total > 0 and p_hat > args.max_rate:
        print(
            f"\nGATE FAIL: discrimination {p_hat:.1%} exceeds max-rate {args.max_rate:.0%}",
            file=sys.stderr,
        )
        return 1

    print(f"\nGATE PASS: discrimination {p_hat:.1%} ≤ max-rate {args.max_rate:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
