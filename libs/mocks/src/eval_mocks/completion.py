"""Task Completion metric (spec §9.1): binary, deterministic, hash-based.

The ground truth is hashed through the *same* canonicalizer and ignore rules
as the trial DB, so incidental fields (e.g. mock-written timestamps) never
poison the comparison.
"""

from __future__ import annotations

from typing import Any

from .db import ScenarioDB


def task_completion(db: ScenarioDB, ground_truth_db: dict[str, Any]) -> int:
    """1 if the final DB state exactly matches the ground truth, else 0."""
    return int(db.canonical_hash() == db.hash_of(ground_truth_db))


def completion_report(db: ScenarioDB, ground_truth_db: dict[str, Any]) -> dict[str, Any]:
    """Score plus both hashes and field-level diffs (for the drill-down UI)."""
    hash_actual = db.canonical_hash()
    hash_expected = db.hash_of(ground_truth_db)
    return {
        "score": int(hash_actual == hash_expected),
        "hash_actual": hash_actual,
        "hash_expected": hash_expected,
        "diffs": db.diff(ground_truth_db),
    }
