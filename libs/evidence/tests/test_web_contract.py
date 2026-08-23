"""Lock the browser's displayed evidence identity to the Python authority."""

from __future__ import annotations

import re
from pathlib import Path

from eval_evidence import (
    EQUIVALENCE_TABLE_VERSION,
    EVIDENCE_CONTRACT_VERSION,
    LEGACY_CONTRACT_VERSION,
    MATCHER_VERSION,
    MODEL_CLAIM_CONTRACT_VERSION,
)

ROOT = Path(__file__).parents[3]
TYPESCRIPT_CONTRACT = ROOT / "web" / "src" / "api" / "types.ts"
RUN_DESIGNER = ROOT / "web" / "src" / "screens" / "RunDesigner.tsx"


def test_typescript_condition_evidence_identity_matches_python_authority() -> None:
    source = TYPESCRIPT_CONTRACT.read_text(encoding="utf-8")
    marker = source.split("CONDITION_EVIDENCE_UI_CONTRACT_START", maxsplit=1)[1].split(
        "CONDITION_EVIDENCE_UI_CONTRACT_END", maxsplit=1
    )[0]
    expected_pairs = {
        "legacy_unclassified": LEGACY_CONTRACT_VERSION,
        "harness_evidence": EVIDENCE_CONTRACT_VERSION,
        "model_claim_experimental": MODEL_CLAIM_CONTRACT_VERSION,
    }
    for mode, version in expected_pairs.items():
        assert re.search(rf"\b{mode}: '{re.escape(version)}'", marker)
    assert re.search(
        rf"CONDITION_EVIDENCE_MATCHER_VERSION = '{re.escape(MATCHER_VERSION)}'", marker
    )
    assert re.search(
        "CONDITION_EVIDENCE_EQUIVALENCE_TABLE_VERSION = "
        rf"'{re.escape(EQUIVALENCE_TABLE_VERSION)}'",
        marker,
    )


def test_ordinary_designer_has_no_headline_or_prefetch_control_residue() -> None:
    source = RUN_DESIGNER.read_text(encoding="utf-8")
    assert "state_driver: 'harness_context'" not in source
    assert '<option value="harness_context">' not in source
    assert "transactional_prefetch_enabled: true" not in source
    assert "Harness context · reliable" not in source
    assert "qualified run" not in source
