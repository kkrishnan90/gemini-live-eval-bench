from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
CORPUS = ROOT / "qualification" / "condition-evidence" / "development-conformance-v1"


def _script():
    spec = importlib.util.spec_from_file_location(
        "condition_evidence_report", ROOT / "scripts" / "condition_evidence_report.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_cli_emits_verified_non_authoritative_json(capsys) -> None:
    script = _script()
    assert script.main([str(CORPUS)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["evidence_grade"] == "development_conformance"
    assert report["release_verdict_authority"] is False
    assert len(report["case_outcomes"]) == 20


def test_report_cli_exclusive_output_refuses_overwrite(tmp_path: Path, capsys) -> None:
    script = _script()
    output = tmp_path / "report.json"
    assert script.main([str(CORPUS), "--output", str(output)]) == 0
    original = output.read_bytes()
    assert script.main([str(CORPUS), "--output", str(output)]) == 2
    assert output.read_bytes() == original
    assert "refused" in capsys.readouterr().err
