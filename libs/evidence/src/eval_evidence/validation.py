"""Fail-closed validation for the versioned condition-evidence contract."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice, product

from eval_schemas import AgentSpeechPredicate, DecisionNode, Scenario, SimulatorConfig

from .matcher import (
    EQUIVALENCE_TABLE_VERSION,
    MATCHER_VERSION,
    canonical_json,
    match_speech_predicate,
    normalize_text,
    normalize_tokens,
)

LEGACY_CONTRACT_VERSION = "legacy-v1"
MODEL_CLAIM_CONTRACT_VERSION = "model-claim-v1"
EVIDENCE_CONTRACT_VERSION = "harness-evidence-v1"
_VERSION_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*-v[1-9][0-9]*$")
_GENERIC_VARIANTS = {
    normalize_text(value)
    for value in ("ok", "okay", "sure", "yes", "yeah", "haan", "han", "हाँ", "हां")
}
MAX_CONCEPT_GROUPS = 8
MAX_VARIANTS_PER_GROUP = 8
MAX_SYNTHETIC_EXEMPLARS = 4096


@dataclass(frozen=True)
class EvidenceViolation:
    code: str
    detail: str
    node_id: str | None = None


@dataclass(frozen=True)
class EvidenceValidationReport:
    violations: tuple[EvidenceViolation, ...]

    @property
    def ok(self) -> bool:
        return not self.violations


def _walk_tree(nodes: list[DecisionNode]) -> Iterable[DecisionNode]:
    for node in nodes:
        yield node
        yield from _walk_tree(node.children)


def is_typed_evidence_candidate(scenario: Scenario) -> bool:
    """Return whether a scenario contains any v1 typed-evidence authoring.

    Historical scenarios may contain legacy text or name-level tool-result
    predicates.  Those remain reviewable for control/experimental series.
    Any explicit node kind, structured speech/attempt predicate, or
    expectation binding opts the *whole* scenario into the harness contract;
    partial migrations therefore fail validation instead of being mistaken
    for wholly legacy content.
    """

    nodes = tuple(_walk_tree(scenario.decision_tree))
    return any(
        node.evidence_kind != "legacy_unclassified"
        or node.required_agent_speech
        or node.required_tool_attempts
        or any(predicate.expectation_id for predicate in node.required_tool_results)
        for node in nodes
    ) or any(call.expectation_id for call in scenario.expected_tool_calls)


def evidence_instrument_identity(simulator_config: SimulatorConfig) -> dict[str, object]:
    """Return the known, versioned instrument fields bound to a run/message."""

    mode = simulator_config.condition_evidence_mode
    return {
        "mode": mode,
        "contract_version": simulator_config.evidence_contract_version,
        "matcher_applied": mode == "harness_evidence",
        "matcher_version": MATCHER_VERSION,
        "equivalence_table_version": EQUIVALENCE_TABLE_VERSION,
    }


def evidence_instrument_series_key(
    simulator_config_hash: str,
    simulator_config: SimulatorConfig,
) -> str:
    """Bind one config snapshot to the exact deterministic evidence instrument."""

    if not re.fullmatch(r"[0-9a-f]{64}", simulator_config_hash):
        raise ValueError("simulator_config_hash must be a lowercase SHA-256 digest")
    payload = {
        "simulator_config_hash": simulator_config_hash,
        "condition_evidence_instrument": evidence_instrument_identity(simulator_config),
    }
    canonical = canonical_json(payload)
    if canonical is None:  # pragma: no cover - the fixed payload is always JSON-safe
        raise ValueError("condition evidence series identity is not canonical JSON")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _synthetic_exemplars(predicate: AgentSpeechPredicate) -> tuple[str, ...]:
    combinations = product(
        *(
            tuple(variant.text for variant in group.variants)
            for group in predicate.required_concepts
        )
    )
    return tuple(
        " ".join(variants) for variants in islice(combinations, MAX_SYNTHETIC_EXEMPLARS + 1)
    )


def _validate_speech_predicate(
    scenario: Scenario,
    node: DecisionNode,
    predicate: AgentSpeechPredicate,
) -> list[EvidenceViolation]:
    violations: list[EvidenceViolation] = []
    concept_ids: set[str] = set()
    if len(predicate.required_concepts) > MAX_CONCEPT_GROUPS:
        violations.append(
            EvidenceViolation(
                code="too_many_concept_groups",
                node_id=node.node_id,
                detail=(
                    f"predicate {predicate.predicate_id!r} exceeds "
                    f"{MAX_CONCEPT_GROUPS} concept groups"
                ),
            )
        )
    for group in predicate.required_concepts:
        if group.concept_id in concept_ids:
            violations.append(
                EvidenceViolation(
                    code="duplicate_concept_id",
                    node_id=node.node_id,
                    detail=f"predicate {predicate.predicate_id!r} repeats {group.concept_id!r}",
                )
            )
        concept_ids.add(group.concept_id)
        variant_ids: set[str] = set()
        if len(group.variants) > MAX_VARIANTS_PER_GROUP:
            violations.append(
                EvidenceViolation(
                    code="too_many_concept_variants",
                    node_id=node.node_id,
                    detail=(
                        f"concept {group.concept_id!r} exceeds {MAX_VARIANTS_PER_GROUP} variants"
                    ),
                )
            )
        for variant in group.variants:
            if variant.variant_id in variant_ids:
                violations.append(
                    EvidenceViolation(
                        code="duplicate_variant_id",
                        node_id=node.node_id,
                        detail=f"concept {group.concept_id!r} repeats {variant.variant_id!r}",
                    )
                )
            variant_ids.add(variant.variant_id)
            normalized = normalize_text(variant.text)
            if normalized in _GENERIC_VARIANTS:
                violations.append(
                    EvidenceViolation(
                        code="generic_speech_variant",
                        node_id=node.node_id,
                        detail=(
                            f"variant {variant.variant_id!r} is non-discriminative: {normalized!r}"
                        ),
                    )
                )
            variant_tokens = normalize_tokens(variant.text)
            for entity in scenario.entities:
                entity_tokens = normalize_tokens(entity.value)
                if entity_tokens and len(entity_tokens) <= len(variant_tokens):
                    if any(
                        variant_tokens[index : index + len(entity_tokens)] == entity_tokens
                        for index in range(len(variant_tokens) - len(entity_tokens) + 1)
                    ):
                        violations.append(
                            EvidenceViolation(
                                code="entity_value_leakage",
                                node_id=node.node_id,
                                detail=(
                                    f"variant {variant.variant_id!r} contains scenario entity "
                                    f"value for {entity.type!r}"
                                ),
                            )
                        )

    if not predicate.negation_cues and not predicate.forbidden_cues:
        violations.append(
            EvidenceViolation(
                code="missing_polarity_guard",
                node_id=node.node_id,
                detail=f"predicate {predicate.predicate_id!r} has no polarity/refusal cues",
            )
        )

    exemplars = _synthetic_exemplars(predicate)
    if len(exemplars) > MAX_SYNTHETIC_EXEMPLARS:
        violations.append(
            EvidenceViolation(
                code="synthetic_corpus_too_large",
                node_id=node.node_id,
                detail=(
                    f"predicate {predicate.predicate_id!r} exceeds "
                    f"{MAX_SYNTHETIC_EXEMPLARS} bounded exemplar combinations"
                ),
            )
        )
        exemplars = exemplars[:MAX_SYNTHETIC_EXEMPLARS]
    for exemplar in exemplars:
        if not match_speech_predicate(exemplar, predicate).matched:
            violations.append(
                EvidenceViolation(
                    code="positive_fixture_does_not_match",
                    node_id=node.node_id,
                    detail=(
                        f"predicate {predicate.predicate_id!r} rejects one of its "
                        "bounded positive exemplars"
                    ),
                )
            )
            break
        for negation_cue in predicate.negation_cues:
            negated = f"{negation_cue} {exemplar}"
            if match_speech_predicate(negated, predicate).matched:
                violations.append(
                    EvidenceViolation(
                        code="negation_guard_ineffective",
                        node_id=node.node_id,
                        detail=(
                            f"predicate {predicate.predicate_id!r} accepts an exemplar "
                            f"negated by {negation_cue!r}"
                        ),
                    )
                )
                break
    return violations


def _validate_node_classes(
    scenario: Scenario,
    nodes: list[DecisionNode],
) -> list[EvidenceViolation]:
    violations: list[EvidenceViolation] = []
    predicate_ids: set[str] = set()
    node_ids: set[str] = set()
    for node in nodes:
        if node.node_id in node_ids:
            violations.append(
                EvidenceViolation(
                    code="duplicate_node_id",
                    node_id=node.node_id,
                    detail=f"duplicate decision node id {node.node_id!r}",
                )
            )
        node_ids.add(node.node_id)
        if node.evidence_kind == "legacy_unclassified":
            violations.append(
                EvidenceViolation(
                    code="legacy_node_in_harness",
                    node_id=node.node_id,
                    detail="headline harness evidence requires an explicit node evidence kind",
                )
            )
            continue
        if node.required_agent_text:
            violations.append(
                EvidenceViolation(
                    code="legacy_text_predicate_in_harness",
                    node_id=node.node_id,
                    detail="required_agent_text is historical/experimental only",
                )
            )
        if node.evidence_kind == "speech_prompt":
            if not node.required_agent_speech:
                violations.append(
                    EvidenceViolation(
                        code="speech_prompt_without_speech_evidence",
                        node_id=node.node_id,
                        detail="speech_prompt requires at least one structured speech predicate",
                    )
                )
            if node.required_tool_results or node.required_tool_attempts:
                violations.append(
                    EvidenceViolation(
                        code="mixed_evidence_kind",
                        node_id=node.node_id,
                        detail="speech_prompt cannot carry tool-result or attempt predicates",
                    )
                )
        elif not node.required_tool_results and not node.required_tool_attempts:
            violations.append(
                EvidenceViolation(
                    code="tool_fulfillment_without_tool_evidence",
                    node_id=node.node_id,
                    detail="tool_fulfillment requires result or attempt evidence",
                )
            )

        for predicate in node.required_agent_speech:
            if predicate.predicate_id in predicate_ids:
                violations.append(
                    EvidenceViolation(
                        code="duplicate_predicate_id",
                        node_id=node.node_id,
                        detail=f"duplicate speech predicate id {predicate.predicate_id!r}",
                    )
                )
            predicate_ids.add(predicate.predicate_id)
            violations.extend(_validate_speech_predicate(scenario, node, predicate))
    return violations


def _validate_expected_tools(
    scenario: Scenario,
    nodes: list[DecisionNode],
) -> list[EvidenceViolation]:
    violations: list[EvidenceViolation] = []
    expected_by_id = {}
    expected_orders: set[int] = set()
    expected_shapes: dict[tuple[str, str], str] = {}
    for call in scenario.expected_tool_calls:
        if not call.expectation_id:
            if call.required:
                violations.append(
                    EvidenceViolation(
                        code="required_tool_without_expectation_id",
                        detail=f"required expected tool {call.name!r} has no expectation_id",
                    )
                )
            continue
        if call.expectation_id in expected_by_id:
            violations.append(
                EvidenceViolation(
                    code="duplicate_expectation_id",
                    detail=f"duplicate expected-tool id {call.expectation_id!r}",
                )
            )
        expected_by_id[call.expectation_id] = call
        arguments_json = canonical_json(call.arguments)
        if arguments_json is None:
            violations.append(
                EvidenceViolation(
                    code="expected_tool_arguments_not_canonical_json",
                    detail=f"expected tool {call.expectation_id!r} has non-JSON arguments",
                )
            )
        else:
            shape = (call.name, arguments_json)
            previous_id = expected_shapes.get(shape)
            if previous_id is not None:
                violations.append(
                    EvidenceViolation(
                        code="duplicate_expected_tool_shape",
                        detail=(
                            f"expected tools {previous_id!r} and {call.expectation_id!r} "
                            "have the same canonical name/arguments shape"
                        ),
                    )
                )
            else:
                expected_shapes[shape] = call.expectation_id
        if call.order is None:
            violations.append(
                EvidenceViolation(
                    code="expected_tool_without_order",
                    detail=f"expected tool {call.expectation_id!r} has no deterministic order",
                )
            )
        elif call.order in expected_orders:
            violations.append(
                EvidenceViolation(
                    code="duplicate_expected_tool_order",
                    detail=f"multiple expected tools declare order {call.order}",
                )
            )
        else:
            expected_orders.add(call.order)

    result_ids: set[str] = set()
    for node in nodes:
        for predicate in node.required_tool_results:
            expectation_id = predicate.expectation_id
            if not expectation_id or expectation_id not in expected_by_id:
                violations.append(
                    EvidenceViolation(
                        code="unknown_result_expectation",
                        node_id=node.node_id,
                        detail=f"tool result references unknown expectation {expectation_id!r}",
                    )
                )
                continue
            result_ids.add(expectation_id)
            expected = expected_by_id[expectation_id]
            if predicate.tool_name != expected.name:
                violations.append(
                    EvidenceViolation(
                        code="result_tool_name_mismatch",
                        node_id=node.node_id,
                        detail=(
                            f"expectation {expectation_id!r} names {expected.name!r}, "
                            f"not {predicate.tool_name!r}"
                        ),
                    )
                )
            if not predicate.result_path:
                violations.append(
                    EvidenceViolation(
                        code="result_predicate_without_path",
                        node_id=node.node_id,
                        detail=f"expectation {expectation_id!r} has names-only result evidence",
                    )
                )
        for predicate in node.required_tool_attempts:
            if predicate.expectation_id not in expected_by_id:
                violations.append(
                    EvidenceViolation(
                        code="unknown_attempt_expectation",
                        node_id=node.node_id,
                        detail=(
                            f"tool attempt references unknown expectation "
                            f"{predicate.expectation_id!r}"
                        ),
                    )
                )

    for expectation_id, call in expected_by_id.items():
        if call.required and expectation_id not in result_ids:
            violations.append(
                EvidenceViolation(
                    code="required_tool_without_result_predicate",
                    detail=(
                        f"required expectation {expectation_id!r} has no exact result predicate"
                    ),
                )
            )
    return violations


def _validate_ambiguity(nodes: list[DecisionNode]) -> list[EvidenceViolation]:
    # Fulfillment-node speech can only tighten exact tool/DB authority, so a
    # lexical collision there cannot authorize a transition. Including it in
    # this matrix would reject valid repeated confirmations without improving
    # headline safety; speech_prompt is the only class with lexical authority.
    predicates = [
        (node.node_id, predicate)
        for node in nodes
        if node.evidence_kind == "speech_prompt"
        for predicate in node.required_agent_speech
    ]
    violations: list[EvidenceViolation] = []
    reported: set[tuple[str, str]] = set()
    for index, (node_id, predicate) in enumerate(predicates):
        for other_node_id, other in predicates[index + 1 :]:
            if node_id == other_node_id:
                continue
            corpus = (
                *_synthetic_exemplars(predicate)[:MAX_SYNTHETIC_EXEMPLARS],
                *_synthetic_exemplars(other)[:MAX_SYNTHETIC_EXEMPLARS],
            )
            co_satisfies = any(
                match_speech_predicate(exemplar, predicate).matched
                and match_speech_predicate(exemplar, other).matched
                for exemplar in corpus
            )
            key = tuple(sorted((predicate.predicate_id, other.predicate_id)))
            if co_satisfies and key not in reported:
                reported.add(key)
                violations.append(
                    EvidenceViolation(
                        code="ambiguous_speech_predicates",
                        node_id=node_id,
                        detail=(
                            f"speech predicates {predicate.predicate_id!r} ({node_id}) and "
                            f"{other.predicate_id!r} ({other_node_id}) co-satisfy a positive "
                            "synthetic turn"
                        ),
                    )
                )
    return violations


def validate_scenario_evidence(
    scenario: Scenario,
    simulator_config: SimulatorConfig,
) -> EvidenceValidationReport:
    """Validate one immutable scenario/config pair for its selected series."""

    violations: list[EvidenceViolation] = []
    version = simulator_config.evidence_contract_version
    if not _VERSION_PATTERN.fullmatch(version):
        violations.append(
            EvidenceViolation(
                code="invalid_evidence_contract_version",
                detail=f"invalid evidence contract version {version!r}",
            )
        )

    mode = simulator_config.condition_evidence_mode
    expected_version = {
        "legacy_unclassified": LEGACY_CONTRACT_VERSION,
        "model_claim_experimental": MODEL_CLAIM_CONTRACT_VERSION,
        "harness_evidence": EVIDENCE_CONTRACT_VERSION,
    }[mode]
    if version != expected_version:
        violations.append(
            EvidenceViolation(
                code="evidence_contract_version_mismatch",
                detail=f"{mode} requires evidence_contract_version={expected_version!r}",
            )
        )

    if simulator_config.backend == "gemini_live_native" and mode == "legacy_unclassified":
        violations.append(
            EvidenceViolation(
                code="live_native_requires_explicit_evidence_mode",
                detail="Gemini Live native runs require harness or experimental evidence mode",
            )
        )

    if mode != "harness_evidence":
        return EvidenceValidationReport(tuple(violations))

    nodes = list(_walk_tree(scenario.decision_tree))
    if not is_typed_evidence_candidate(scenario):
        violations.append(
            EvidenceViolation(
                code="legacy_scenario_in_harness",
                detail="headline harness evidence requires typed scenario evidence",
            )
        )
    violations.extend(_validate_node_classes(scenario, nodes))
    violations.extend(_validate_expected_tools(scenario, nodes))
    violations.extend(_validate_ambiguity(nodes))
    return EvidenceValidationReport(tuple(violations))
