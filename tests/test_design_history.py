"""Prove the quarantined design history matches the live preservation ref."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
PRESERVATION_REF = "wip/preserve-20260823-pre-remediation"
PRESERVATION_COMMIT = "67ff745034b8e5407a187fd1e751881f76423e8c"
ARCHIVE_ROOT = ROOT / "docs" / "design-history" / "pre-remediation"
INDEX = ROOT / "docs" / "design-history" / "README.md"

EXPECTED = {
    "voice-realism-fix-plan-v2-live-simulator.md": ("bf32fa4ebb6ad3964aa51101568cf9f964185bb1"),
    "voice-realism-research-report.md": "6787b46520380912425304d98891824fc851237d",
    "realism-fix-plan.md": "d36b75c17b763d0c3ccf8b2a1d43e0526609f47b",
    "realism-v010-plan.md": "d2c4138c0eaeb8da6b7a9e91ae985df829cc6d33",
    "audio-qualification-v0.11.10.md": "bfb74573ecaa3da6e82fe5c54519113e8ce95424",
}


def _git(*args: str, text: bool = False) -> bytes | str:
    completed = subprocess.run(  # noqa: S603 - fixed argv, read-only Git inspection
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=text,
    )
    return completed.stdout


def _git_blob_oid(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


def test_archive_matches_the_live_preservation_ref_byte_for_byte() -> None:
    resolved = str(_git("rev-parse", f"{PRESERVATION_REF}^{{commit}}", text=True)).strip()
    assert resolved == PRESERVATION_COMMIT

    for filename, expected_oid in EXPECTED.items():
        restored = (ARCHIVE_ROOT / filename).read_bytes()
        preserved = _git("cat-file", "blob", f"{PRESERVATION_REF}:docs/{filename}")
        assert isinstance(preserved, bytes)
        assert restored == preserved
        assert _git_blob_oid(restored) == expected_oid


def test_archive_index_carries_provenance_and_non_authority_warnings() -> None:
    index = INDEX.read_text(encoding="utf-8")
    assert "HISTORICAL / NON-AUTHORITATIVE" in index
    assert PRESERVATION_REF in index
    assert PRESERVATION_COMMIT in index
    assert "must never be edited" in index
    assert "current authority governs" in index
    assert "k=1" in index
    assert "same-family/self-review" in index
    assert "cannot pass or block any current release" in index
    assert "0b71f621-70ae-44d2-be33-9d7d7a27b459" in index
    for filename, expected_oid in EXPECTED.items():
        assert filename in index
        assert expected_oid in index
        assert not (ROOT / "docs" / filename).exists()
