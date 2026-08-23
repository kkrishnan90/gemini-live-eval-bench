from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from eval_evidence import (
    CorpusError,
    corpus_identity,
    evaluate_corpus,
    load_corpus,
    summarize_candidate_trials,
    wilson_interval,
)

ROOT = Path(__file__).parents[3]
CORPUS = ROOT / "qualification" / "condition-evidence" / "development-conformance-v1"
FILES = ("predicates.json", "cases.jsonl", "labels.jsonl")


def _copy_corpus(tmp_path: Path) -> Path:
    target = tmp_path / "corpus"
    shutil.copytree(CORPUS, target)
    return target


def _refresh_manifest(root: Path) -> None:
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digests = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in FILES}
    manifest["files"] = {name: {"sha256": digest} for name, digest in digests.items()}
    manifest["corpus_sha256"] = corpus_identity(digests)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def test_development_corpus_is_hash_bound_and_non_authoritative() -> None:
    bundle = load_corpus(CORPUS)
    assert bundle.corpus_version == "development-conformance-hi-en-v1"
    assert bundle.evidence_grade == "development_conformance"
    assert bundle.release_verdict_authority is False
    assert len(bundle.cases) == 20

    report = evaluate_corpus(bundle)
    assert report["corpus_sha256"] == bundle.corpus_sha256
    assert report["release_verdict_authority"] is False
    assert "no multiplicity correction" in report["statistical_interpretation"]
    assert report["metrics"]["interruption_leakage"]["count"] == 0
    assert set(report["metrics"]["interruption_leakage"]["suppressed_raw_match_case_ids"]) == {
        "rider-interrupted",
        "rider-incomplete",
        "account-flushed",
    }
    # This intentionally small development set exposes matcher limitations;
    # CI must never convert its descriptive metrics into a qualification pass.
    assert report["metrics"]["overall"]["fp"] >= 1
    assert report["metrics"]["overall"]["fn"] >= 1
    assert report["metrics"]["cross_node_collision"]["count"] == 0
    assert "multi-intent-explicit" not in report["metrics"]["cross_node_collision"]["case_ids"]


def test_one_byte_mutation_refuses_the_entire_report(tmp_path: Path) -> None:
    corpus = _copy_corpus(tmp_path)
    cases = corpus / "cases.jsonl"
    data = bytearray(cases.read_bytes())
    data[10] ^= 1
    cases.write_bytes(data)

    with pytest.raises(CorpusError, match="SHA-256 mismatch for cases.jsonl"):
        evaluate_corpus(load_corpus(corpus))


def test_cases_cannot_embed_blinded_labels_even_with_refreshed_hash(tmp_path: Path) -> None:
    corpus = _copy_corpus(tmp_path)
    path = corpus / "cases.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["authorized_predicate_ids"] = ["ask-rider-id-v1"]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    _refresh_manifest(corpus)

    with pytest.raises(CorpusError, match=r"extra=\['authorized_predicate_ids'\]"):
        load_corpus(corpus)


def test_self_asserted_human_grade_is_not_a_promotion_path(tmp_path: Path) -> None:
    corpus = _copy_corpus(tmp_path)
    manifest_path = corpus / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["evidence_grade"] = "blinded_human"
    manifest["release_verdict_authority"] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(CorpusError, match="development_conformance corpora only"):
        load_corpus(corpus)


def test_wilson_interval_matches_hand_computed_reference() -> None:
    low, high = wilson_interval(5, 10) or (None, None)
    assert low == pytest.approx(0.236593, abs=1e-6)
    assert high == pytest.approx(0.763407, abs=1e-6)
    assert wilson_interval(0, 0) is None


def _trial_dir(root: Path, trial_id: str, series_key: str, reprompts: int) -> Path:
    directory = root / trial_id
    directory.mkdir()
    payload = {
        "trial_id": trial_id,
        "end_reason": "condition_evidence_exhausted" if reprompts > 2 else "goal_resolved",
        "usage": {
            "condition_evidence": {
                "instrument_series_key": series_key,
                "candidate_invalid_reason": (
                    "condition_evidence_exhausted" if reprompts > 2 else None
                ),
                "candidate_invalid_action_id": "ask-rider-id" if reprompts > 2 else None,
                "nodes": [
                    {
                        "node_id": "ask-rider-id",
                        "node_kind": "speech_prompt",
                        "decision_checks": reprompts + 1,
                        "authorized_checks": int(reprompts == 0),
                        "denied_checks": reprompts,
                        "reprompt_count": reprompts,
                        "authorization_sources": {"evaluated_agent_speech_prompt": reprompts + 1},
                        "reprompt_sources": {"evaluated_agent_speech_prompt": reprompts},
                        "matched_variant_counts": {"rider-en": int(reprompts == 0)},
                        "resolved": reprompts == 0,
                    }
                ],
            }
        },
    }
    (directory / "trial_result.json").write_text(json.dumps(payload), encoding="utf-8")
    return directory


def test_candidate_report_retains_raw_distributions_and_invalids(tmp_path: Path) -> None:
    one = _trial_dir(tmp_path, "trial-1", "a" * 64, 0)
    two = _trial_dir(tmp_path, "trial-2", "a" * 64, 3)

    report = summarize_candidate_trials([one, two])
    node = report["node_distributions"][0]
    assert node["reprompt_counts"] == [0, 3]
    assert node["decision_checks"] == [1, 4]
    assert report["unresolved_condition_invalids"] == [
        {
            "trial_id": "trial-2",
            "reason": "condition_evidence_exhausted",
            "action_id": "ask-rider-id",
        }
    ]


def test_candidate_report_refuses_mixed_or_missing_series(tmp_path: Path) -> None:
    one = _trial_dir(tmp_path, "trial-1", "a" * 64, 0)
    two = _trial_dir(tmp_path, "trial-2", "b" * 64, 0)
    with pytest.raises(CorpusError, match="missing or mixed"):
        summarize_candidate_trials([one, two])
