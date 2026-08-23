"""Hash-verified offline corpus evaluation for candidate speech predicates.

The bundled corpus is development conformance evidence only.  This module
does not implement a promotion-grade switch: a future blinded-human corpus
needs a separately reviewed labeler/procedure manifest and human approval.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_schemas import AgentSpeechPredicate

from .matcher import EQUIVALENCE_TABLE_VERSION, MATCHER_VERSION, match_speech_predicate

CORPUS_MANIFEST_SCHEMA = "condition-evidence-corpus-manifest-v1"
DEVELOPMENT_EVIDENCE_GRADE = "development_conformance"
_CORPUS_FILES = ("predicates.json", "cases.jsonl", "labels.jsonl")
_ELIGIBILITIES = frozenset({"completed", "interrupted", "flushed", "incomplete"})
_SCRIPTS = frozenset({"Deva", "Latn", "Mixed"})


class CorpusError(ValueError):
    """The corpus cannot be trusted or evaluated as declared."""


@dataclass(frozen=True)
class PredicateEntry:
    node_id: str
    predicate: AgentSpeechPredicate


@dataclass(frozen=True)
class CorpusCase:
    case_id: str
    locale: str
    script: str
    register: str
    tags: tuple[str, ...]
    transcript: str
    eligibility: str


@dataclass(frozen=True)
class CorpusLabel:
    case_id: str
    semantic_predicate_ids: tuple[str, ...]
    authorized_predicate_ids: tuple[str, ...]


@dataclass(frozen=True)
class CorpusBundle:
    root: Path
    corpus_version: str
    corpus_sha256: str
    evidence_grade: str
    release_verdict_authority: bool
    predicates: tuple[PredicateEntry, ...]
    cases: tuple[CorpusCase, ...]
    labels: tuple[CorpusLabel, ...]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def corpus_identity(file_digests: Mapping[str, str]) -> str:
    """Return a delimiter-safe digest over fixed path names and raw digests."""

    if set(file_digests) != set(_CORPUS_FILES):
        raise CorpusError(f"manifest must hash exactly {list(_CORPUS_FILES)!r}")
    digest = hashlib.sha256()
    for name in _CORPUS_FILES:
        raw_name = name.encode("utf-8")
        try:
            raw_digest = bytes.fromhex(file_digests[name])
        except ValueError as exc:
            raise CorpusError(f"invalid SHA-256 for {name}") from exc
        if len(raw_digest) != 32:
            raise CorpusError(f"invalid SHA-256 for {name}")
        digest.update(len(raw_name).to_bytes(4, "big"))
        digest.update(raw_name)
        digest.update(len(raw_digest).to_bytes(4, "big"))
        digest.update(raw_digest)
    return digest.hexdigest()


def _object(value: Any, *, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CorpusError(f"{context} must be an object")
    return value


def _keys(value: Mapping[str, Any], *, required: set[str], allowed: set[str], context: str) -> None:
    missing = required - set(value)
    extra = set(value) - allowed
    if missing or extra:
        raise CorpusError(
            f"{context} fields invalid: missing={sorted(missing)}, extra={sorted(extra)}"
        )


def _nonempty(value: Any, *, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CorpusError(f"{context} must be a non-empty string")
    return value


def _string_list(value: Any, *, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise CorpusError(f"{context} must be a list of non-empty strings")
    if len(set(value)) != len(value):
        raise CorpusError(f"{context} contains duplicate values")
    return tuple(value)


def _json_lines(data: bytes, *, filename: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CorpusError(f"{filename} is not UTF-8") from exc
    for line_no, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            raise CorpusError(f"{filename}:{line_no} contains a blank line")
        try:
            rows.append(_object(json.loads(raw), context=f"{filename}:{line_no}"))
        except json.JSONDecodeError as exc:
            raise CorpusError(f"{filename}:{line_no} is invalid JSON") from exc
    if not rows:
        raise CorpusError(f"{filename} must not be empty")
    return rows


def _load_predicates(data: bytes) -> tuple[PredicateEntry, ...]:
    try:
        payload = _object(json.loads(data), context="predicates.json")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorpusError("predicates.json is invalid UTF-8 JSON") from exc
    _keys(
        payload,
        required={"schema_version", "predicates"},
        allowed={"schema_version", "predicates"},
        context="predicates.json",
    )
    if payload["schema_version"] != "condition-evidence-predicates-v1":
        raise CorpusError("unsupported predicates schema_version")
    rows = payload["predicates"]
    if not isinstance(rows, list) or not rows:
        raise CorpusError("predicates.json predicates must be a non-empty list")
    entries: list[PredicateEntry] = []
    predicate_ids: set[str] = set()
    for index, raw in enumerate(rows):
        row = _object(raw, context=f"predicates[{index}]")
        _keys(
            row,
            required={"node_id", "predicate"},
            allowed={"node_id", "predicate"},
            context=f"predicates[{index}]",
        )
        node_id = _nonempty(row["node_id"], context=f"predicates[{index}].node_id")
        try:
            predicate = AgentSpeechPredicate.model_validate(row["predicate"])
        except Exception as exc:  # noqa: BLE001 - report one corpus-boundary error
            raise CorpusError(f"predicates[{index}].predicate is invalid: {exc}") from exc
        if predicate.predicate_id in predicate_ids:
            raise CorpusError(f"duplicate predicate_id {predicate.predicate_id!r}")
        predicate_ids.add(predicate.predicate_id)
        entries.append(PredicateEntry(node_id=node_id, predicate=predicate))
    return tuple(entries)


def _load_cases(data: bytes) -> tuple[CorpusCase, ...]:
    cases: list[CorpusCase] = []
    seen: set[str] = set()
    for index, row in enumerate(_json_lines(data, filename="cases.jsonl"), start=1):
        context = f"cases.jsonl:{index}"
        _keys(
            row,
            required={
                "case_id",
                "locale",
                "script",
                "register",
                "tags",
                "transcript",
                "eligibility",
            },
            allowed={
                "case_id",
                "locale",
                "script",
                "register",
                "tags",
                "transcript",
                "eligibility",
            },
            context=context,
        )
        case_id = _nonempty(row["case_id"], context=f"{context}.case_id")
        if case_id in seen:
            raise CorpusError(f"duplicate case_id {case_id!r}")
        seen.add(case_id)
        script = _nonempty(row["script"], context=f"{context}.script")
        if script not in _SCRIPTS:
            raise CorpusError(f"{context}.script must be one of {sorted(_SCRIPTS)}")
        eligibility = _nonempty(row["eligibility"], context=f"{context}.eligibility")
        if eligibility not in _ELIGIBILITIES:
            raise CorpusError(f"{context}.eligibility must be one of {sorted(_ELIGIBILITIES)}")
        cases.append(
            CorpusCase(
                case_id=case_id,
                locale=_nonempty(row["locale"], context=f"{context}.locale"),
                script=script,
                register=_nonempty(row["register"], context=f"{context}.register"),
                tags=_string_list(row["tags"], context=f"{context}.tags"),
                transcript=_nonempty(row["transcript"], context=f"{context}.transcript"),
                eligibility=eligibility,
            )
        )
    return tuple(cases)


def _load_labels(data: bytes) -> tuple[CorpusLabel, ...]:
    labels: list[CorpusLabel] = []
    seen: set[str] = set()
    for index, row in enumerate(_json_lines(data, filename="labels.jsonl"), start=1):
        context = f"labels.jsonl:{index}"
        _keys(
            row,
            required={"case_id", "semantic_predicate_ids", "authorized_predicate_ids"},
            allowed={"case_id", "semantic_predicate_ids", "authorized_predicate_ids"},
            context=context,
        )
        case_id = _nonempty(row["case_id"], context=f"{context}.case_id")
        if case_id in seen:
            raise CorpusError(f"duplicate label case_id {case_id!r}")
        seen.add(case_id)
        labels.append(
            CorpusLabel(
                case_id=case_id,
                semantic_predicate_ids=_string_list(
                    row["semantic_predicate_ids"],
                    context=f"{context}.semantic_predicate_ids",
                ),
                authorized_predicate_ids=_string_list(
                    row["authorized_predicate_ids"],
                    context=f"{context}.authorized_predicate_ids",
                ),
            )
        )
    return tuple(labels)


def load_corpus(root: str | Path) -> CorpusBundle:
    """Verify the whole bundle before parsing or returning any evidence."""

    root = Path(root)
    manifest_path = root / "manifest.json"
    try:
        manifest = _object(
            json.loads(manifest_path.read_text(encoding="utf-8")), context="manifest.json"
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorpusError("manifest.json is missing or invalid") from exc
    _keys(
        manifest,
        required={
            "schema_version",
            "corpus_version",
            "evidence_grade",
            "release_verdict_authority",
            "matcher_version",
            "equivalence_table_version",
            "files",
            "corpus_sha256",
        },
        allowed={
            "schema_version",
            "corpus_version",
            "evidence_grade",
            "release_verdict_authority",
            "matcher_version",
            "equivalence_table_version",
            "files",
            "corpus_sha256",
        },
        context="manifest.json",
    )
    if manifest["schema_version"] != CORPUS_MANIFEST_SCHEMA:
        raise CorpusError("unsupported corpus manifest schema_version")
    if manifest["evidence_grade"] != DEVELOPMENT_EVIDENCE_GRADE:
        raise CorpusError("Commit 8 accepts development_conformance corpora only")
    if manifest["release_verdict_authority"] is not False:
        raise CorpusError("development corpus cannot have release verdict authority")
    if manifest["matcher_version"] != MATCHER_VERSION:
        raise CorpusError("corpus matcher_version does not match the installed matcher")
    if manifest["equivalence_table_version"] != EQUIVALENCE_TABLE_VERSION:
        raise CorpusError("corpus equivalence_table_version does not match the installed table")
    files = _object(manifest["files"], context="manifest.files")
    if set(files) != set(_CORPUS_FILES):
        raise CorpusError(f"manifest must list exactly {list(_CORPUS_FILES)!r}")

    raw_files: dict[str, bytes] = {}
    digests: dict[str, str] = {}
    for name in _CORPUS_FILES:
        entry = _object(files[name], context=f"manifest.files.{name}")
        _keys(
            entry,
            required={"sha256"},
            allowed={"sha256"},
            context=f"manifest.files.{name}",
        )
        try:
            raw = (root / name).read_bytes()
        except OSError as exc:
            raise CorpusError(f"cannot read corpus file {name}") from exc
        actual = _sha256(raw)
        if entry["sha256"] != actual:
            raise CorpusError(f"SHA-256 mismatch for {name}")
        raw_files[name] = raw
        digests[name] = actual
    actual_identity = corpus_identity(digests)
    if manifest["corpus_sha256"] != actual_identity:
        raise CorpusError("corpus_sha256 does not match the verified file identity")

    predicates = _load_predicates(raw_files["predicates.json"])
    cases = _load_cases(raw_files["cases.jsonl"])
    labels = _load_labels(raw_files["labels.jsonl"])
    case_ids = {case.case_id for case in cases}
    label_ids = {label.case_id for label in labels}
    if case_ids != label_ids:
        raise CorpusError(
            "case/label identities differ: "
            f"missing_labels={sorted(case_ids - label_ids)}, "
            f"orphan_labels={sorted(label_ids - case_ids)}"
        )
    predicate_ids = {entry.predicate.predicate_id for entry in predicates}
    cases_by_id = {case.case_id: case for case in cases}
    for label in labels:
        referenced = set(label.semantic_predicate_ids) | set(label.authorized_predicate_ids)
        unknown = referenced - predicate_ids
        if unknown:
            raise CorpusError(
                f"label {label.case_id!r} references unknown predicates {sorted(unknown)}"
            )
        if not set(label.authorized_predicate_ids) <= set(label.semantic_predicate_ids):
            raise CorpusError(
                f"label {label.case_id!r} authorizes a predicate without semantic ground truth"
            )
        if cases_by_id[label.case_id].eligibility != "completed" and label.authorized_predicate_ids:
            raise CorpusError(f"ineligible case {label.case_id!r} cannot authorize a predicate")

    return CorpusBundle(
        root=root,
        corpus_version=_nonempty(manifest["corpus_version"], context="manifest.corpus_version"),
        corpus_sha256=actual_identity,
        evidence_grade=manifest["evidence_grade"],
        release_verdict_authority=False,
        predicates=predicates,
        cases=cases,
        labels=labels,
    )


def wilson_interval(
    successes: int, total: int, *, z: float = 1.959963984540054
) -> list[float] | None:
    """Two-sided Wilson score interval; descriptive, not a significance test."""

    if total <= 0:
        return None
    if successes < 0 or successes > total:
        raise ValueError("successes must be between zero and total")
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total**2))
        / denominator
    )
    return [center - margin, center + margin]


def _metric(tp: int, fp: int, tn: int, fn: int) -> dict[str, Any]:
    precision_n = tp + fp
    recall_n = tp + fn
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": (tp / precision_n if precision_n else None),
        "precision_wilson95": wilson_interval(tp, precision_n),
        "recall": (tp / recall_n if recall_n else None),
        "recall_wilson95": wilson_interval(tp, recall_n),
    }


def _confusion(outcomes: Iterable[dict[str, Any]], predicate_ids: set[str]) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for outcome in outcomes:
        expected = set(outcome["expected_authorized_predicate_ids"])
        predicted = set(outcome["predicted_authorized_predicate_ids"])
        for predicate_id in predicate_ids:
            is_expected = predicate_id in expected
            is_predicted = predicate_id in predicted
            tp += is_expected and is_predicted
            fp += not is_expected and is_predicted
            tn += not is_expected and not is_predicted
            fn += is_expected and not is_predicted
    return _metric(int(tp), int(fp), int(tn), int(fn))


def evaluate_corpus(bundle: CorpusBundle) -> dict[str, Any]:
    """Evaluate exact matcher behavior while enforcing playout eligibility."""

    labels = {label.case_id: label for label in bundle.labels}
    predicate_by_id = {entry.predicate.predicate_id: entry.predicate for entry in bundle.predicates}
    node_by_predicate = {entry.predicate.predicate_id: entry.node_id for entry in bundle.predicates}
    all_predicate_ids = set(predicate_by_id)
    outcomes: list[dict[str, Any]] = []
    for case in bundle.cases:
        label = labels[case.case_id]
        raw_matches = sorted(
            predicate_id
            for predicate_id, predicate in predicate_by_id.items()
            if match_speech_predicate(case.transcript, predicate).matched
        )
        authorized = raw_matches if case.eligibility == "completed" else []
        outcomes.append(
            {
                "case_id": case.case_id,
                "locale": case.locale,
                "script": case.script,
                "register": case.register,
                "tags": list(case.tags),
                "eligibility": case.eligibility,
                "expected_semantic_predicate_ids": list(label.semantic_predicate_ids),
                "expected_authorized_predicate_ids": list(label.authorized_predicate_ids),
                "raw_matched_predicate_ids": raw_matches,
                "predicted_authorized_predicate_ids": authorized,
            }
        )

    def by_case_field(field: str) -> dict[str, Any]:
        values = sorted({str(outcome[field]) for outcome in outcomes})
        return {
            value: _confusion(
                (outcome for outcome in outcomes if outcome[field] == value),
                all_predicate_ids,
            )
            for value in values
        }

    by_predicate = {
        predicate_id: _confusion(outcomes, {predicate_id})
        for predicate_id in sorted(all_predicate_ids)
    }
    by_node = {
        node_id: _confusion(
            outcomes,
            {
                predicate_id
                for predicate_id, mapped_node in node_by_predicate.items()
                if mapped_node == node_id
            },
        )
        for node_id in sorted(set(node_by_predicate.values()))
    }
    eligible = [outcome for outcome in outcomes if outcome["eligibility"] == "completed"]
    cross_node_collisions: list[str] = []
    for outcome in eligible:
        predicted_nodes = {
            node_by_predicate[predicate_id]
            for predicate_id in outcome["predicted_authorized_predicate_ids"]
        }
        expected_nodes = {
            node_by_predicate[predicate_id]
            for predicate_id in outcome["expected_authorized_predicate_ids"]
        }
        # A deliberately multi-intent utterance may authorize multiple nodes.
        # Count only unexpected cross-node authorization as a collision.
        if expected_nodes and predicted_nodes - expected_nodes:
            cross_node_collisions.append(outcome["case_id"])
    negation_cases = [outcome for outcome in eligible if "negation" in outcome["tags"]]
    negation_false_positives = [
        outcome["case_id"]
        for outcome in negation_cases
        if outcome["predicted_authorized_predicate_ids"]
        and not outcome["expected_authorized_predicate_ids"]
    ]
    ineligible = [outcome for outcome in outcomes if outcome["eligibility"] != "completed"]
    interruption_leakage = [
        outcome["case_id"]
        for outcome in ineligible
        if outcome["predicted_authorized_predicate_ids"]
    ]
    suppressed_raw = [
        outcome["case_id"] for outcome in ineligible if outcome["raw_matched_predicate_ids"]
    ]
    unmatched = [
        outcome["case_id"]
        for outcome in eligible
        if set(outcome["expected_authorized_predicate_ids"])
        - set(outcome["predicted_authorized_predicate_ids"])
    ]
    return {
        "schema_version": "condition-evidence-corpus-report-v1",
        "corpus_version": bundle.corpus_version,
        "corpus_sha256": bundle.corpus_sha256,
        "evidence_grade": bundle.evidence_grade,
        "release_verdict_authority": bundle.release_verdict_authority,
        "matcher_version": MATCHER_VERSION,
        "equivalence_table_version": EQUIVALENCE_TABLE_VERSION,
        "statistical_interpretation": (
            "descriptive per-slice Wilson 95% intervals; no multiplicity correction, "
            "significance test, qualification threshold, or release verdict"
        ),
        "case_outcomes": outcomes,
        "metrics": {
            "overall": _confusion(outcomes, all_predicate_ids),
            "by_locale": by_case_field("locale"),
            "by_script": by_case_field("script"),
            "by_node": by_node,
            "by_predicate": by_predicate,
            "cross_node_collision": {
                "count": len(cross_node_collisions),
                "eligible_cases": len(eligible),
                "rate": len(cross_node_collisions) / len(eligible) if eligible else None,
                "case_ids": cross_node_collisions,
            },
            "negation_false_positive": {
                "count": len(negation_false_positives),
                "cases": len(negation_cases),
                "rate": (
                    len(negation_false_positives) / len(negation_cases) if negation_cases else None
                ),
                "case_ids": negation_false_positives,
            },
            "interruption_leakage": {
                "count": len(interruption_leakage),
                "ineligible_cases": len(ineligible),
                "case_ids": interruption_leakage,
                "suppressed_raw_match_case_ids": suppressed_raw,
            },
            "unmatched_valid_paraphrase_case_ids": unmatched,
        },
    }


def summarize_candidate_trials(trial_dirs: Sequence[str | Path]) -> dict[str, Any]:
    """Aggregate raw candidate node distributions without mixing series."""

    trials: list[dict[str, Any]] = []
    series_keys: set[str | None] = set()
    node_distributions: dict[str, dict[str, Any]] = {}
    for raw_dir in trial_dirs:
        path = Path(raw_dir) / "trial_result.json"
        try:
            payload = _object(json.loads(path.read_text(encoding="utf-8")), context=str(path))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CorpusError(f"cannot read candidate trial result {path}") from exc
        usage = _object(payload.get("usage"), context=f"{path}.usage")
        evidence = _object(
            usage.get("condition_evidence"), context=f"{path}.usage.condition_evidence"
        )
        series_key = evidence.get("instrument_series_key")
        series_keys.add(str(series_key) if series_key is not None else None)
        nodes = evidence.get("nodes")
        if not isinstance(nodes, list):
            raise CorpusError(f"{path} lacks raw condition-evidence node rows")
        trial_row = {
            "trial_id": _nonempty(payload.get("trial_id"), context=f"{path}.trial_id"),
            "end_reason": str(payload.get("end_reason", "")),
            "candidate_invalid_reason": evidence.get("candidate_invalid_reason"),
            "candidate_invalid_action_id": evidence.get("candidate_invalid_action_id"),
            "nodes": nodes,
        }
        trials.append(trial_row)
        for raw_node in nodes:
            node = _object(raw_node, context=f"{path}.node")
            node_id = _nonempty(node.get("node_id"), context=f"{path}.node_id")
            aggregate = node_distributions.setdefault(
                node_id,
                {
                    "node_id": node_id,
                    "node_kind": node.get("node_kind"),
                    "decision_checks": [],
                    "denied_checks": [],
                    "reprompt_counts": [],
                    "resolved": [],
                    "authorization_sources": Counter(),
                    "reprompt_sources": Counter(),
                    "matched_variant_counts": Counter(),
                },
            )
            aggregate["decision_checks"].append(int(node.get("decision_checks", 0)))
            aggregate["denied_checks"].append(int(node.get("denied_checks", 0)))
            aggregate["reprompt_counts"].append(int(node.get("reprompt_count", 0)))
            aggregate["resolved"].append(bool(node.get("resolved", False)))
            for field_name in (
                "authorization_sources",
                "reprompt_sources",
                "matched_variant_counts",
            ):
                values = node.get(field_name, {})
                if not isinstance(values, Mapping):
                    raise CorpusError(f"{path}.{node_id}.{field_name} must be an object")
                aggregate[field_name].update({str(k): int(v) for k, v in values.items()})
    if not trials:
        raise CorpusError("candidate trial report requires at least one trial directory")
    if None in series_keys or len(series_keys) != 1:
        raise CorpusError("candidate trial report refuses missing or mixed instrument series")
    rendered_nodes: list[dict[str, Any]] = []
    for node_id in sorted(node_distributions):
        row = node_distributions[node_id]
        rendered_nodes.append(
            {
                **{
                    key: value
                    for key, value in row.items()
                    if key
                    not in {
                        "authorization_sources",
                        "reprompt_sources",
                        "matched_variant_counts",
                    }
                },
                "authorization_sources": dict(sorted(row["authorization_sources"].items())),
                "reprompt_sources": dict(sorted(row["reprompt_sources"].items())),
                "matched_variant_counts": dict(sorted(row["matched_variant_counts"].items())),
            }
        )
    invalids = [
        {
            "trial_id": trial["trial_id"],
            "reason": trial["candidate_invalid_reason"],
            "action_id": trial["candidate_invalid_action_id"],
        }
        for trial in trials
        if trial["candidate_invalid_reason"] is not None
        or trial["end_reason"] == "condition_evidence_exhausted"
    ]
    return {
        "schema_version": "condition-evidence-candidate-trial-report-v1",
        "instrument_series_key": next(iter(series_keys)),
        "release_verdict_authority": False,
        "trials": trials,
        "node_distributions": rendered_nodes,
        "unresolved_condition_invalids": invalids,
    }


__all__ = [
    "CORPUS_MANIFEST_SCHEMA",
    "DEVELOPMENT_EVIDENCE_GRADE",
    "CorpusBundle",
    "CorpusCase",
    "CorpusError",
    "CorpusLabel",
    "PredicateEntry",
    "corpus_identity",
    "evaluate_corpus",
    "load_corpus",
    "summarize_candidate_trials",
    "wilson_interval",
]
