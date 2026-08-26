"""Harness-owned state for the native-audio caller simulator.

The Live model is deliberately *not* the authority for scenario progress.  It
may remember the conversation for prosodic continuity, but before every
substantive response it receives exactly one currently allowed caller action
from this controller.  No child/future action is exposed until the current
action has been committed after a completed caller turn.

Natural-language conditions are confirmed from what the persistent caller
heard.  Conditions backed by ``required_tool_results`` are instead authorized
from the evaluated agent's actual tool responses.  The caller model cannot
self-certify verification, successful writes, or tool-backed facts.
"""

from __future__ import annotations

import copy
import re
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from eval_evidence import (
    MAX_AUDIT_EXCERPT_CHARS,
    canonical_json,
    match_speech_predicate,
    match_tool_result_predicate,
)
from eval_schemas.scenario import (
    AgentSpeechPredicate,
    AgentTextPredicate,
    DecisionNode,
    ExpectedToolCall,
    Scenario,
    ToolAttemptPredicate,
    ToolResultPredicate,
)
from eval_schemas.simulator_config import SimulatorConfig

_POSITIVE_TOOL_CLASSIFICATIONS = frozenset({"valid", "duplicate"})


@dataclass
class AffectiveState:
    """Dynamic emotional and cognitive state of the simulated caller."""

    frustration: float = 0.0
    confusion: float = 0.0
    hurriedness: float = 0.0
    relief: float = 0.0

    def clamp(self) -> None:
        """Clamp all dimensions to [0.0, 1.0]."""
        self.frustration = max(0.0, min(1.0, round(float(self.frustration), 3)))
        self.confusion = max(0.0, min(1.0, round(float(self.confusion), 3)))
        self.hurriedness = max(0.0, min(1.0, round(float(self.hurriedness), 3)))
        self.relief = max(0.0, min(1.0, round(float(self.relief), 3)))

    @property
    def primary_mood(self) -> str:
        """Dominant mood ('neutral', 'frustrated', 'confused', 'hurried', 'relieved')."""
        scores: dict[str, float] = {
            "frustrated": self.frustration,
            "confused": self.confusion,
            "hurried": self.hurriedness,
            "relieved": self.relief,
        }
        max_mood, max_val = max(scores.items(), key=lambda item: item[1])
        if max_val < 0.25:
            return "neutral"
        return max_mood

    def adjust(
        self,
        *,
        frustration: float = 0.0,
        confusion: float = 0.0,
        hurriedness: float = 0.0,
        relief: float = 0.0,
    ) -> None:
        """Add delta adjustments to each dimension and clamp."""
        self.frustration += frustration
        self.confusion += confusion
        self.hurriedness += hurriedness
        self.relief += relief
        self.clamp()


@dataclass(frozen=True)
class CallerAction:
    """The only scenario instruction the simulator is allowed to see now."""

    action_id: str
    condition: str
    instruction: str
    entities: tuple[dict[str, Any], ...] = ()
    terminal: bool = False

    def payload(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SimulatorState:
    """Canonical, deterministic caller state owned by the harness."""

    scenario_id: str
    current_index: int = 0
    committed_action_ids: list[str] = field(default_factory=list)
    heard_observations: list[str] = field(default_factory=list)
    ended: bool = False
    end_reason: str | None = None
    pairing_anomalies: int = 0
    discarded_agent_turns: int = 0
    affective_state: AffectiveState = field(default_factory=AffectiveState)


@dataclass
class ObservedToolEvidence:
    """One immutable-by-default execution fact plus revocable evidence state."""

    tool_call_id: str
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    classification: str
    sequence: int
    cancelled: bool = False


def _ordered_nodes(nodes: list[DecisionNode]) -> list[DecisionNode]:
    ordered: list[DecisionNode] = []
    for node in nodes:
        ordered.append(node)
        ordered.extend(_ordered_nodes(node.children))
    return ordered


class SimulatorStateMachine:
    """Expose one action at a time and advance only after spoken completion."""

    def __init__(
        self,
        scenario: Scenario,
        simulator_config: SimulatorConfig | dict[str, Any] | None = None,
        *,
        audit_callback: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.scenario = scenario
        if isinstance(simulator_config, dict):
            self._condition_evidence_mode = str(
                simulator_config.get("condition_evidence_mode", "legacy_unclassified")
            )
            self._evidence_contract_version = str(
                simulator_config.get("evidence_contract_version", "legacy-v1")
            )
        else:
            self._condition_evidence_mode = str(
                getattr(simulator_config, "condition_evidence_mode", "legacy_unclassified")
            )
            self._evidence_contract_version = str(
                getattr(simulator_config, "evidence_contract_version", "legacy-v1")
            )
        self._audit_callback = audit_callback
        nodes = _ordered_nodes(scenario.decision_tree)
        self._nodes_by_id = {node.node_id: node for node in nodes}
        self._actions: list[CallerAction] = [
            CallerAction(
                action_id="opening",
                condition="At the beginning of the phone call",
                instruction=scenario.user_goal,
                # Scenario entities often include facts intentionally deferred
                # until a later action (identity, OTP, order number, and so on).
                # Exposing them on the implicit opening defeats the one-action-
                # at-a-time contract. Later authored actions carry the values
                # they are allowed to reveal in their own instructions.
                entities=(),
            )
        ]
        self._actions.extend(
            CallerAction(
                action_id=node.node_id,
                condition=node.condition,
                instruction=node.action,
            )
            for node in nodes
        )
        self._tool_predicates: dict[str, tuple[ToolResultPredicate, ...]] = {
            node.node_id: tuple(node.required_tool_results) for node in nodes
        }
        self._tool_attempt_predicates: dict[str, tuple[ToolAttemptPredicate, ...]] = {
            node.node_id: tuple(node.required_tool_attempts) for node in nodes
        }
        self._agent_text_predicates: dict[str, tuple[AgentTextPredicate, ...]] = {
            node.node_id: tuple(node.required_agent_text) for node in nodes
        }
        self._agent_speech_predicates: dict[str, tuple[AgentSpeechPredicate, ...]] = {
            node.node_id: tuple(node.required_agent_speech) for node in nodes
        }
        self._tool_results: dict[str, tuple[str, dict[str, Any]]] = {}
        self._tool_result_sequences: dict[str, int] = {}
        self._observed_tool_evidence: list[ObservedToolEvidence] = []
        self._expected_calls_by_id: dict[str, ExpectedToolCall] = {
            call.expectation_id: call
            for call in scenario.expected_tool_calls
            if call.expectation_id is not None
        }
        self._expected_ids_by_shape: dict[tuple[str, str], str] = {}
        for expectation_id, call in self._expected_calls_by_id.items():
            arguments_json = canonical_json(call.arguments)
            if arguments_json is not None:
                self._expected_ids_by_shape[(call.name, arguments_json)] = expectation_id
        self._required_expectation_ids = tuple(
            call.expectation_id
            for call in sorted(
                scenario.expected_tool_calls,
                key=lambda item: item.order if item.order is not None else 1_000_000,
            )
            if call.required and call.expectation_id is not None
        )
        self._result_predicates_by_expectation: dict[str, list[ToolResultPredicate]] = {}
        for node in nodes:
            for predicate in node.required_tool_results:
                if predicate.expectation_id is not None:
                    self._result_predicates_by_expectation.setdefault(
                        predicate.expectation_id, []
                    ).append(predicate)
        self._canonical_db_truth: bool | None = None
        self._decision_stats: dict[str, dict[str, Any]] = {}
        self._candidate_invalid_reason: str | None = None
        self._candidate_invalid_action_id: str | None = None
        self._agent_text_buffer: list[str] = []
        self._finished_agent_turns: list[str] = []
        self._discard_until_finished = False
        self._agent_turns: list[str] = []
        self._agent_turn_sequences: list[int] = []
        self._evidence_sequence = 0
        # Text evidence is cumulative only within the currently active caller
        # action. This accepts natural multi-turn prompts (ID first, mobile
        # digits next) without allowing an earlier decision node's wording to
        # authorize a future action.
        self._current_action_agent_turn_start = 0
        self._terminal_required_tools = tuple(
            call.name for call in scenario.expected_tool_calls if call.required
        )
        self._actions.append(
            CallerAction(
                action_id="closing",
                condition="Only after the service agent has clearly resolved the goal",
                instruction=(
                    "If the goal is clearly resolved, say one short, complete goodbye sentence "
                    "in the conversation language and then stop speaking. If the immediately "
                    "previous caller action already thanked or acknowledged the result, do not "
                    "repeat that acknowledgment; say only the goodbye (for example, 'अलविदा।' "
                    "in Hindi or 'Goodbye.' in English). The harness ends the call only after "
                    "your audio is complete. Otherwise ask only for what is still needed."
                ),
                terminal=True,
            )
        )
        self.state = SimulatorState(scenario_id=scenario.scenario_id)

    @property
    def affective_state(self) -> AffectiveState:
        return self.state.affective_state

    @property
    def primary_mood(self) -> str:
        return self.state.affective_state.primary_mood

    def adjust_affective_state(
        self,
        *,
        frustration: float = 0.0,
        confusion: float = 0.0,
        hurriedness: float = 0.0,
        relief: float = 0.0,
    ) -> None:
        """Directly adjust affective state dimensions with clamping."""
        self.state.affective_state.adjust(
            frustration=frustration,
            confusion=confusion,
            hurriedness=hurriedness,
            relief=relief,
        )
        self._emit_audit(
            "affective_state_adjusted",
            affective_state=asdict(self.state.affective_state),
            primary_mood=self.primary_mood,
        )

    def record_repeated_entity_request(self, entity_name: str = "") -> None:
        """Agent asked for an entity that was already communicated; increases frustration."""
        self.state.affective_state.adjust(frustration=0.20, confusion=0.05, relief=-0.10)
        self._emit_audit(
            "affective_state_repeated_entity",
            entity_name=entity_name,
            affective_state=asdict(self.state.affective_state),
            primary_mood=self.primary_mood,
        )

    def record_elapsed_call_duration(self, elapsed_seconds: float) -> None:
        """Adjust hurriedness based on elapsed call duration."""
        if elapsed_seconds > 60.0:
            added_hurriedness = min(0.4, (elapsed_seconds - 60.0) / 180.0 * 0.4)
            self.state.affective_state.hurriedness = max(
                self.state.affective_state.hurriedness, added_hurriedness
            )
            self.state.affective_state.clamp()

    @property
    def _two_phase_agent_evidence(self) -> bool:
        return self._condition_evidence_mode != "legacy_unclassified"

    @property
    def condition_evidence_mode(self) -> str:
        return self._condition_evidence_mode

    def _emit_audit(self, event_type: str, **payload: Any) -> None:
        if self._audit_callback is not None:
            self._audit_callback(event_type, payload)

    def _redact_audit_excerpt(self, text: str) -> str:
        """Redact identifiers/digits before applying the bounded audit cap."""

        redacted = text
        for entity in sorted(
            self.scenario.entities, key=lambda item: len(item.value), reverse=True
        ):
            if entity.value:
                redacted = re.sub(
                    re.escape(entity.value),
                    f"[entity:{entity.type}]",
                    redacted,
                    flags=re.IGNORECASE,
                )

        output: list[str] = []
        index = 0
        while index < len(redacted):
            if redacted[index].isalnum():
                end = index + 1
                while end < len(redacted) and redacted[end].isalnum():
                    end += 1
                token = redacted[index:end]
                has_digit = any(unicodedata.category(char) == "Nd" for char in token)
                has_alpha = any(char.isalpha() for char in token)
                if has_digit and has_alpha:
                    output.append("[identifier]")
                elif has_digit:
                    output.append("[digits]")
                else:
                    output.append(token)
                index = end
                continue
            output.append(redacted[index])
            index += 1
        return "".join(output)[:MAX_AUDIT_EXCERPT_CHARS]

    def observe_tool_result(
        self,
        tool_call_id: str,
        tool_name: str,
        result: dict[str, Any],
        *,
        arguments: dict[str, Any] | None = None,
        classification: str = "valid",
    ) -> None:
        """Record one real response produced for the evaluated agent."""
        self._evidence_sequence += 1
        copied_result = copy.deepcopy(result)
        self._tool_results[tool_call_id] = (tool_name, copied_result)
        self._tool_result_sequences[tool_call_id] = self._evidence_sequence
        observed = ObservedToolEvidence(
            tool_call_id=tool_call_id,
            name=tool_name,
            arguments=copy.deepcopy(arguments or {}),
            result=copied_result,
            classification=classification,
            sequence=self._evidence_sequence,
        )
        self._observed_tool_evidence.append(observed)
        self._emit_audit(
            "condition_evidence_tool_observed",
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            classification=classification,
            expectation_id=self._expectation_id_for(observed),
            sequence=observed.sequence,
        )

    def cancel_tool_results(self, tool_call_ids: list[str]) -> None:
        """Revoke evidence when Vertex cancels the corresponding tool call."""
        for tool_call_id in tool_call_ids:
            self._tool_results.pop(tool_call_id, None)
            self._tool_result_sequences.pop(tool_call_id, None)
            matching_observations = [
                observed
                for observed in self._observed_tool_evidence
                if observed.tool_call_id == tool_call_id
            ]
            for observed in matching_observations:
                observed.cancelled = True
            self._emit_audit(
                "condition_evidence_tool_cancelled",
                tool_call_id=tool_call_id,
                expectation_id=(
                    self._expectation_id_for(matching_observations[-1])
                    if matching_observations
                    else None
                ),
                observed_count=len(matching_observations),
            )

    def observe_canonical_db_truth(self, matches_ground_truth: bool, *, reason: str) -> None:
        """Update boolean-only DB truth after construction, execution, or rollback."""

        previous = self._canonical_db_truth
        self._canonical_db_truth = bool(matches_ground_truth)
        self._emit_audit(
            "condition_evidence_db_truth",
            reason=reason,
            matches_ground_truth=self._canonical_db_truth,
            changed=previous is not None and previous != self._canonical_db_truth,
        )

    def observe_agent_output(self, text: str, finished: bool) -> None:
        """Capture transcription; explicit modes wait for playout truth.

        Provider-side output completion is not evidence that the caller heard
        the words. Explicit evidence modes enqueue the completed transcript;
        only :meth:`observe_agent_playout_end` can commit it. Legacy replay
        retains the historical immediate behavior inside this state-machine
        boundary rather than branching in worker wiring.
        """

        if not self._two_phase_agent_evidence:
            if text:
                self._agent_text_buffer.append(text)
            if finished and self._agent_text_buffer:
                self._commit_heard_agent_turn("".join(self._agent_text_buffer).strip())
                self._agent_text_buffer.clear()
            return

        if self._discard_until_finished:
            if finished:
                self._discard_until_finished = False
                self._emit_audit("agent_evidence_late_transcription_discarded")
            return
        if text:
            self._agent_text_buffer.append(text)
        if finished:
            completed = "".join(self._agent_text_buffer).strip()
            self._agent_text_buffer.clear()
            if completed:
                self._finished_agent_turns.append(completed)
                self._emit_audit(
                    "agent_evidence_transcription_pending",
                    pending_count=len(self._finished_agent_turns),
                )
            else:
                self.state.pairing_anomalies += 1
                self._emit_audit(
                    "agent_evidence_pairing_anomaly",
                    reason="empty_finished_transcription",
                    pairing_anomalies=self.state.pairing_anomalies,
                )

    def _commit_heard_agent_turn(self, text: str) -> None:
        if not text:
            return
        self._evidence_sequence += 1
        self._agent_turns.append(text)
        self._agent_turn_sequences.append(self._evidence_sequence)

    def observe_agent_playout_end(self) -> None:
        """Commit exactly one FIFO transcript after uninterrupted playout.

        Naturalistic provider boundaries can race with transcription. A stray
        end therefore audits and increments the pairing-anomaly counter but
        never authorizes or immediately invalidates the trial.
        """

        if not self._two_phase_agent_evidence:
            return
        if self._finished_agent_turns:
            text = self._finished_agent_turns.pop(0)
            self._commit_heard_agent_turn(text)
            self._emit_audit(
                "agent_evidence_committed",
                sequence=self._agent_turn_sequences[-1],
                excerpt=self._redact_audit_excerpt(text),
                pending_count=len(self._finished_agent_turns),
            )
            return

        unfinished = bool(self._agent_text_buffer)
        self._agent_text_buffer.clear()
        self._discard_until_finished = unfinished
        self.state.pairing_anomalies += 1
        self._emit_audit(
            "agent_evidence_pairing_anomaly",
            reason=(
                "playout_end_before_transcription_finished"
                if unfinished
                else "unpaired_playout_end"
            ),
            pairing_anomalies=self.state.pairing_anomalies,
        )

    def discard_agent_playout(self, reason: str = "interrupted") -> None:
        """Purge the active evidence window for an interrupted/flushed turn."""

        if not self._two_phase_agent_evidence:
            return
        pending_count = len(self._finished_agent_turns)
        unfinished = bool(self._agent_text_buffer)
        self._finished_agent_turns.clear()
        self._agent_text_buffer.clear()
        self._discard_until_finished = unfinished
        discarded = pending_count + int(unfinished)
        self.state.discarded_agent_turns += discarded
        if discarded == 0:
            self.state.pairing_anomalies += 1
        self._emit_audit(
            "agent_evidence_discarded",
            reason=reason,
            discarded_turns=discarded,
            pairing_anomalies=self.state.pairing_anomalies,
        )

    def _clear_unpaired_at_action_boundary(self) -> None:
        if not self._two_phase_agent_evidence:
            return
        pending_count = len(self._finished_agent_turns)
        unfinished = bool(self._agent_text_buffer) or self._discard_until_finished
        if not pending_count and not unfinished:
            return
        self._finished_agent_turns.clear()
        self._agent_text_buffer.clear()
        self._discard_until_finished = False
        discarded = pending_count + int(unfinished)
        self.state.discarded_agent_turns += discarded
        self.state.pairing_anomalies += 1
        self._emit_audit(
            "agent_evidence_boundary_ambiguity",
            pending_finished=pending_count,
            unfinished=unfinished,
            discarded_turns=discarded,
            pairing_anomalies=self.state.pairing_anomalies,
        )

    def authorize_current_condition(self, model_claim: bool) -> tuple[bool, str]:
        """Resolve the current condition from harness evidence when declared."""
        current = self.current_action
        if current.action_id == "opening":
            return self._decision(True, "structural_opening")
        tool_predicates = self._tool_predicates.get(current.action_id, ())
        attempt_predicates = self._tool_attempt_predicates.get(current.action_id, ())
        text_predicates = self._agent_text_predicates.get(current.action_id, ())
        speech_predicates = self._agent_speech_predicates.get(current.action_id, ())
        node = self._nodes_by_id.get(current.action_id)
        if current.terminal and self._condition_evidence_mode == "harness_evidence":
            return self._authorize_harness_terminal()
        if current.terminal and self._terminal_required_tools:
            tool_ok = all(
                self._legacy_successful_tool_seen(name) for name in self._terminal_required_tools
            )
            spoken_after = self._legacy_agent_spoke_after_tool_names(
                self._terminal_required_tools,
                scope_current_action=False,
            )
            return self._decision(
                tool_ok and spoken_after,
                "evaluated_agent_required_tools_and_audio",
            )

        if (
            self._condition_evidence_mode == "harness_evidence"
            and node is not None
            and node.evidence_kind == "speech_prompt"
        ):
            speech_ok, matched_variants, excerpt = self._speech_predicates_satisfied(
                speech_predicates
            )
            return self._decision(
                speech_ok,
                "evaluated_agent_speech_prompt",
                predicate_ids=tuple(predicate.predicate_id for predicate in speech_predicates),
                matched_variant_ids=matched_variants,
                excerpt=excerpt,
            )

        if (
            self._condition_evidence_mode == "harness_evidence"
            and node is not None
            and node.evidence_kind == "tool_fulfillment"
        ):
            return self._authorize_harness_tool_fulfillment(
                tool_predicates,
                attempt_predicates,
                speech_predicates,
            )

        if not tool_predicates and not attempt_predicates and not text_predicates:
            if self._condition_evidence_mode == "harness_evidence":
                return self._decision(False, "missing_harness_evidence")
            source = (
                "model_claim_experimental"
                if self._condition_evidence_mode == "model_claim_experimental"
                else "caller_audio_claim"
            )
            return self._decision(model_claim, source)
        # The shared harness validator guarantees tool_fulfillment nodes carry
        # exact tool evidence. Speech predicates can tighten that authority,
        # but this runtime path must never let speech replace it.
        tool_ok = all(self._legacy_predicate_satisfied(predicate) for predicate in tool_predicates)
        text_ok = all(self._text_predicate_satisfied(predicate) for predicate in text_predicates)
        speech_ok, matched_variants, excerpt = self._speech_predicates_satisfied(speech_predicates)
        spoken_after = (
            self._legacy_agent_spoke_after_tool_predicates(tool_predicates)
            if tool_predicates
            else True
        )
        return self._decision(
            tool_ok and text_ok and speech_ok and spoken_after,
            "evaluated_agent_evidence",
            predicate_ids=tuple(predicate.predicate_id for predicate in speech_predicates),
            matched_variant_ids=matched_variants,
            excerpt=excerpt,
        )

    def _expectation_id_for(self, observed: ObservedToolEvidence) -> str | None:
        arguments_json = canonical_json(observed.arguments)
        if arguments_json is None:
            return None
        return self._expected_ids_by_shape.get((observed.name, arguments_json))

    def _positive_attempts(self, expectation_id: str) -> list[ObservedToolEvidence]:
        return [
            observed
            for observed in self._observed_tool_evidence
            if not observed.cancelled
            and observed.classification in _POSITIVE_TOOL_CLASSIFICATIONS
            and self._expectation_id_for(observed) == expectation_id
        ]

    def _matching_result_attempt(
        self,
        expectation_id: str,
        predicates: tuple[ToolResultPredicate, ...] | list[ToolResultPredicate],
    ) -> ObservedToolEvidence | None:
        """Require the latest exact attempt to satisfy the whole predicate group."""

        attempts = self._positive_attempts(expectation_id)
        if not attempts:
            return None
        latest = max(attempts, key=lambda observed: observed.sequence)
        if all(
            match_tool_result_predicate(latest.result, predicate).matched
            for predicate in predicates
        ):
            return latest
        return None

    def _attempt_predicate_result(
        self,
        predicate: ToolAttemptPredicate,
    ) -> tuple[bool, int | None]:
        attempts = self._positive_attempts(predicate.expectation_id)
        if predicate.outcome != "any":
            attempts = [
                observed
                for observed in attempts
                if ("error" in observed.result) == (predicate.outcome == "error")
            ]
        count = len(attempts)
        matched = count >= predicate.min_attempts and (
            predicate.max_attempts is None or count <= predicate.max_attempts
        )
        latest_sequence = max((observed.sequence for observed in attempts), default=None)
        return matched, latest_sequence

    def _bound_order_stream(self) -> tuple[int, ...] | None:
        stream: list[int] = []
        for observed in sorted(self._observed_tool_evidence, key=lambda item: item.sequence):
            if observed.cancelled or observed.classification not in _POSITIVE_TOOL_CLASSIFICATIONS:
                continue
            expectation_id = self._expectation_id_for(observed)
            if expectation_id is None:
                continue
            order = self._expected_calls_by_id[expectation_id].order
            if order is None:
                return None
            stream.append(order)
        return tuple(stream)

    def _tool_order_ok(self) -> bool:
        stream = self._bound_order_stream()
        if stream is None:
            return False
        return all(left <= right for left, right in zip(stream, stream[1:], strict=False))

    def _unbound_tool_attempt_count(self) -> int:
        """Count invalid/undeclared calls even when their positive evidence is cancelled."""

        return sum(
            1
            for observed in self._observed_tool_evidence
            if observed.classification not in _POSITIVE_TOOL_CLASSIFICATIONS
            or self._expectation_id_for(observed) is None
        )

    def _authorize_harness_tool_fulfillment(
        self,
        result_predicates: tuple[ToolResultPredicate, ...],
        attempt_predicates: tuple[ToolAttemptPredicate, ...],
        speech_predicates: tuple[AgentSpeechPredicate, ...],
    ) -> tuple[bool, str]:
        grouped_results: dict[str, list[ToolResultPredicate]] = {}
        for predicate in result_predicates:
            if predicate.expectation_id is not None:
                grouped_results.setdefault(predicate.expectation_id, []).append(predicate)

        qualifying_sequences: list[int] = []
        matched_expectation_ids: list[str] = []
        result_ok = True
        for expectation_id, predicates in grouped_results.items():
            observed = self._matching_result_attempt(expectation_id, predicates)
            if observed is None:
                result_ok = False
                continue
            matched_expectation_ids.append(expectation_id)
            qualifying_sequences.append(observed.sequence)

        attempt_ok = True
        for predicate in attempt_predicates:
            matched, latest_sequence = self._attempt_predicate_result(predicate)
            attempt_ok = attempt_ok and matched
            if matched:
                matched_expectation_ids.append(predicate.expectation_id)
                if latest_sequence is not None:
                    qualifying_sequences.append(latest_sequence)

        latest_sequence = max(qualifying_sequences, default=None)
        speech_ok, matched_variants, excerpt = self._speech_predicates_satisfied(
            speech_predicates,
            after_sequence=latest_sequence,
        )
        spoken_after = (
            self._agent_spoke_after_sequence(latest_sequence)
            if latest_sequence is not None and not speech_predicates
            else True
        )
        order_ok = self._tool_order_ok()
        authorized = result_ok and attempt_ok and speech_ok and spoken_after and order_ok
        evidence_ids = tuple(
            [
                f"result:{predicate.expectation_id}:{predicate.result_path}"
                for predicate in result_predicates
            ]
            + [
                (
                    f"attempt:{predicate.expectation_id}:{predicate.outcome}:"
                    f"{predicate.min_attempts}:{predicate.max_attempts}"
                )
                for predicate in attempt_predicates
            ]
        )
        return self._decision(
            authorized,
            "evaluated_agent_tool_fulfillment",
            predicate_ids=tuple(predicate.predicate_id for predicate in speech_predicates),
            matched_variant_ids=matched_variants,
            excerpt=excerpt,
            expectation_ids=tuple(dict.fromkeys(matched_expectation_ids)),
            evidence_ids=evidence_ids,
            order_ok=order_ok,
        )

    def _authorize_harness_terminal(self) -> tuple[bool, str]:
        matched: dict[str, ObservedToolEvidence] = {}
        for expectation_id in self._required_expectation_ids:
            predicates = self._result_predicates_by_expectation.get(expectation_id, ())
            if not predicates:
                continue
            observed = self._matching_result_attempt(expectation_id, predicates)
            if observed is not None:
                matched[expectation_id] = observed

        required_ok = len(matched) == len(self._required_expectation_ids)
        order_ok = self._tool_order_ok()
        unbound_count = self._unbound_tool_attempt_count()
        latest_required_sequence = max(
            (observed.sequence for observed in matched.values()),
            default=None,
        )
        if latest_required_sequence is None:
            spoken_after = bool(self._agent_turn_sequences[self._current_action_agent_turn_start :])
        else:
            spoken_after = self._agent_spoke_after_sequence(
                latest_required_sequence,
                scope_current_action=False,
            )
        canonical_ok = self._canonical_db_truth is True
        authorized = (
            required_ok and order_ok and unbound_count == 0 and canonical_ok and spoken_after
        )
        return self._decision(
            authorized,
            "evaluated_agent_terminal_truth",
            expectation_ids=tuple(matched),
            evidence_ids=tuple(
                f"result:{predicate.expectation_id}:{predicate.result_path}"
                for expectation_id in self._required_expectation_ids
                for predicate in self._result_predicates_by_expectation.get(expectation_id, ())
            ),
            order_ok=order_ok,
            canonical_db_truth=self._canonical_db_truth,
            unauthorized_attempt_count=unbound_count,
        )

    def _speech_predicates_satisfied(
        self,
        predicates: tuple[AgentSpeechPredicate, ...],
        *,
        after_sequence: int | None = None,
    ) -> tuple[bool, tuple[str, ...], str]:
        """Match each predicate within one heard turn; never concatenate turns."""

        if not predicates:
            return True, (), ""
        relevant_turns = list(
            zip(
                self._agent_turns[self._current_action_agent_turn_start :],
                self._agent_turn_sequences[self._current_action_agent_turn_start :],
                strict=True,
            )
        )
        if after_sequence is not None:
            relevant_turns = [
                (turn, sequence) for turn, sequence in relevant_turns if sequence > after_sequence
            ]
        matched_variants: list[str] = []
        excerpts: list[str] = []
        for predicate in predicates:
            matched = None
            matched_turn = ""
            for turn, _sequence in relevant_turns:
                result = match_speech_predicate(turn, predicate)
                if result.matched:
                    matched = result
                    matched_turn = turn
                    break
            if matched is None:
                return (
                    False,
                    tuple(matched_variants),
                    (self._redact_audit_excerpt(relevant_turns[-1][0]) if relevant_turns else ""),
                )
            matched_variants.extend(matched.matched_variant_ids)
            # Use the original heard turn so runtime redaction happens before
            # the audit cap; the matcher's already-bounded excerpt is not a
            # persistence-safe redaction boundary.
            excerpts.append(matched_turn)
        return (
            True,
            tuple(matched_variants),
            self._redact_audit_excerpt(" | ".join(excerpts)),
        )

    def _decision(
        self,
        authorized: bool,
        source: str,
        *,
        predicate_ids: tuple[str, ...] = (),
        matched_variant_ids: tuple[str, ...] = (),
        excerpt: str = "",
        expectation_ids: tuple[str, ...] = (),
        evidence_ids: tuple[str, ...] = (),
        order_ok: bool | None = None,
        canonical_db_truth: bool | None = None,
        unauthorized_attempt_count: int | None = None,
    ) -> tuple[bool, str]:
        node = self._nodes_by_id.get(self.current_action.action_id)
        stats = self._node_stats(self.current_action.action_id)
        stats["decision_checks"] += 1
        stats["authorized_checks" if authorized else "denied_checks"] += 1
        stats["authorization_sources"][source] = stats["authorization_sources"].get(source, 0) + 1
        for variant_id in matched_variant_ids:
            stats["matched_variant_counts"][variant_id] = (
                stats["matched_variant_counts"].get(variant_id, 0) + 1
            )
        self._emit_audit(
            "condition_evidence_decision",
            mode=self._condition_evidence_mode,
            contract_version=self._evidence_contract_version,
            action_id=self.current_action.action_id,
            node_kind=(node.evidence_kind if node is not None else "structural"),
            source=source,
            authorized=authorized,
            predicate_ids=list(predicate_ids),
            matched_variant_ids=list(matched_variant_ids),
            excerpt=excerpt,
            expectation_ids=list(expectation_ids),
            evidence_ids=list(evidence_ids),
            order_ok=order_ok,
            canonical_db_truth=canonical_db_truth,
            unauthorized_attempt_count=unauthorized_attempt_count,
            pairing_anomalies=self.state.pairing_anomalies,
        )
        return authorized, source

    def _node_stats(self, action_id: str) -> dict[str, Any]:
        node = self._nodes_by_id.get(action_id)
        return self._decision_stats.setdefault(
            action_id,
            {
                "node_id": action_id,
                "node_kind": (
                    node.evidence_kind
                    if node is not None
                    else ("structural" if action_id == "opening" else "terminal")
                ),
                "decision_checks": 0,
                "authorized_checks": 0,
                "denied_checks": 0,
                "reprompt_count": 0,
                "authorization_sources": {},
                "reprompt_sources": {},
                "matched_variant_counts": {},
            },
        )

    def record_condition_retry(self, source: str) -> int:
        """Count one unresolved-condition reprompt actually emitted to the caller.

        Returns the action's total reprompt count so callers can bound the
        reprompt loop (see live_native.MAX_CONDITION_REPROMPTS): an action
        whose condition can never authorize (e.g. an undeclared-but-instructed
        agent tool call keeping unbound_count > 0 at the terminal node) must
        end as condition_evidence_exhausted instead of consuming the entire
        trial budget re-asking the same question.
        """

        stats = self._node_stats(self.current_action.action_id)
        stats["reprompt_count"] += 1
        stats["reprompt_sources"][source] = stats["reprompt_sources"].get(source, 0) + 1
        self.state.affective_state.adjust(frustration=0.15, confusion=0.10, relief=-0.10)
        self._emit_audit(
            "condition_evidence_retry",
            action_id=self.current_action.action_id,
            source=source,
            retry_count=stats["reprompt_count"],
            affective_state=asdict(self.state.affective_state),
            primary_mood=self.primary_mood,
        )
        return int(stats["reprompt_count"])

    def mark_candidate_invalid(self, reason: str) -> None:
        """Persist an instrument-invalid outcome without inventing caller intent."""

        self._candidate_invalid_reason = reason
        self._candidate_invalid_action_id = self.current_action.action_id
        self._emit_audit(
            "condition_evidence_candidate_invalid",
            action_id=self._candidate_invalid_action_id,
            reason=reason,
        )

    def _legacy_successful_tool_seen(self, required_name: str) -> bool:
        return any(
            name == required_name and "error" not in result
            for name, result in self._tool_results.values()
        )

    def _text_predicate_satisfied(self, predicate: AgentTextPredicate) -> bool:
        relevant_turns = self._agent_turns[self._current_action_agent_turn_start :]
        if not relevant_turns:
            return False
        evidence = "\n".join(relevant_turns).casefold()
        return any(phrase.casefold() in evidence for phrase in predicate.any_of)

    def _legacy_predicate_satisfied(self, predicate: ToolResultPredicate) -> bool:
        for tool_name, result in self._tool_results.values():
            if tool_name != predicate.tool_name or "error" in result:
                continue
            if predicate.result_path is None:
                return True
            if match_tool_result_predicate(result, predicate).matched:
                return True
        return False

    def _legacy_agent_spoke_after_tool_predicates(
        self, predicates: tuple[ToolResultPredicate, ...]
    ) -> bool:
        required_sequences: list[int] = []
        for predicate in predicates:
            matches = [
                self._tool_result_sequences[call_id]
                for call_id, (tool_name, result) in self._tool_results.items()
                if tool_name == predicate.tool_name
                and "error" not in result
                and (
                    predicate.result_path is None
                    or match_tool_result_predicate(result, predicate).matched
                )
            ]
            if not matches:
                return False
            required_sequences.append(max(matches))
        return self._agent_spoke_after_sequence(max(required_sequences))

    def _legacy_agent_spoke_after_tool_names(
        self,
        names: tuple[str, ...],
        *,
        scope_current_action: bool = True,
    ) -> bool:
        required_sequences: list[int] = []
        for name in names:
            matches = [
                self._tool_result_sequences[call_id]
                for call_id, (tool_name, result) in self._tool_results.items()
                if tool_name == name and "error" not in result
            ]
            if not matches:
                return False
            required_sequences.append(max(matches))
        return self._agent_spoke_after_sequence(
            max(required_sequences),
            scope_current_action=scope_current_action,
        )

    def _agent_spoke_after_sequence(
        self,
        sequence: int,
        *,
        scope_current_action: bool = True,
    ) -> bool:
        relevant = (
            self._agent_turn_sequences[self._current_action_agent_turn_start :]
            if scope_current_action
            else self._agent_turn_sequences
        )
        return any(agent_sequence > sequence for agent_sequence in relevant)

    def _latest_tool_result(self, tool_name: str) -> dict[str, Any] | None:
        """Return the newest observed result for ``tool_name``."""
        for observed_name, result in reversed(tuple(self._tool_results.values())):
            if observed_name == tool_name:
                return result
        return None

    def retry_previous_action_if_requested(self) -> CallerAction | None:
        """Re-open the preceding caller action after a real recovery request.

        A noisy evaluated model may mishear a correctly spoken identifier,
        receive a failed verification result, and ask the caller to repeat it.
        The linear state machine has already committed that identity action at
        this point. Rewind one node only when evaluated-agent evidence proves
        a retry: either its newest relevant tool result failed or it audibly
        repeats all of the previous action's authored request predicates.
        """
        index = self.state.current_index
        if self.state.ended or index <= 1:
            return None
        previous = self._actions[index - 1]
        if previous.terminal or previous.action_id == "opening":
            return None

        previous_text_predicates = self._agent_text_predicates.get(previous.action_id, ())
        text_retry = bool(previous_text_predicates) and all(
            self._text_predicate_satisfied(predicate) for predicate in previous_text_predicates
        )
        failed_tool_retry = False
        for predicate in self._tool_predicates.get(self.current_action.action_id, ()):
            latest = self._latest_tool_result(predicate.tool_name)
            if latest is not None and "error" in latest:
                failed_tool_retry = True
                break
        if not text_retry and not failed_tool_retry:
            return None

        if (
            self.state.committed_action_ids
            and self.state.committed_action_ids[-1] == previous.action_id
        ):
            self.state.committed_action_ids.pop()
        self.state.current_index = index - 1
        self.state.affective_state.adjust(frustration=0.25, confusion=0.15, relief=-0.20)
        return self.current_action

    @property
    def current_action(self) -> CallerAction:
        index = min(self.state.current_index, len(self._actions) - 1)
        return self._actions[index]

    def get_next_caller_action(self, heard_summary: str = "") -> dict[str, Any]:
        """Record the observation and return only the current action.

        Deliberately absent from the response: the remaining graph, ground
        truth DB, expected tool calls, future entities, and future actions.
        """
        summary = heard_summary.strip()
        if summary:
            self.state.heard_observations.append(summary)
        return {
            "scenario_id": self.state.scenario_id,
            "action": self.current_action.payload(),
            "already_committed": list(self.state.committed_action_ids),
        }

    def commit_current_action(self, action_id: str | None = None) -> CallerAction:
        """Commit the action that was just audibly completed.

        A model-supplied id is checked, never trusted to jump the graph.
        Repeated commits of the immediately prior id are idempotent so a
        retried tool response cannot skip a node.
        """
        current = self.current_action
        if action_id is not None and action_id != current.action_id:
            if self.state.committed_action_ids and action_id == self.state.committed_action_ids[-1]:
                return current
            raise ValueError(
                f"cannot commit caller action {action_id!r}; current action is "
                f"{current.action_id!r}"
            )
        if current.action_id not in self.state.committed_action_ids:
            # Prompt authorization only releases this caller instruction. The
            # caller's own audible completion reaches this method later; ASK
            # evidence never auto-commits the corresponding REVEAL action.
            self._clear_unpaired_at_action_boundary()
            self.state.committed_action_ids.append(current.action_id)
            if self.state.current_index < len(self._actions) - 1:
                self.state.current_index += 1
                self._current_action_agent_turn_start = len(self._agent_turns)
            is_terminal = current.terminal or current.action_id == "closing"
            if is_terminal:
                self.state.affective_state.adjust(relief=0.40, frustration=-0.30, confusion=-0.20)
            else:
                self.state.affective_state.adjust(relief=0.20, frustration=-0.15, confusion=-0.10)
        return self.current_action

    def end_call(self, reason: str) -> None:
        self.state.ended = True
        self.state.end_reason = reason

    def snapshot(self) -> dict[str, Any]:
        return {
            **asdict(self.state),
            "current_action": self.current_action.payload(),
            "observed_tool_results": [
                {
                    "tool_call_id": observed.tool_call_id,
                    "tool_name": observed.name,
                    "classification": observed.classification,
                    "expectation_id": self._expectation_id_for(observed),
                    "cancelled": observed.cancelled,
                    "sequence": observed.sequence,
                }
                for observed in self._observed_tool_evidence
            ],
            "observed_agent_turns": list(self._agent_turns),
            "condition_evidence": self.evidence_summary(),
        }

    def evidence_summary(self) -> dict[str, Any]:
        """Small candidate-grade observability block persisted with results."""

        node_ids = ["opening", *self._nodes_by_id, "closing"]
        node_rows: list[dict[str, Any]] = []
        for action_id in node_ids:
            stats = copy.deepcopy(self._node_stats(action_id))
            stats["resolved"] = action_id in self.state.committed_action_ids or (
                action_id == "closing"
                and self.state.ended
                and self.current_action.action_id == "closing"
            )
            for field_name in (
                "authorization_sources",
                "reprompt_sources",
                "matched_variant_counts",
            ):
                stats[field_name] = dict(sorted(stats[field_name].items()))
            node_rows.append(stats)
        return {
            "mode": self._condition_evidence_mode,
            "committed_agent_turns": len(self._agent_turns),
            "pending_agent_turns": len(self._finished_agent_turns),
            "pairing_anomalies": self.state.pairing_anomalies,
            "discarded_agent_turns": self.state.discarded_agent_turns,
            "observed_tool_attempts": len(self._observed_tool_evidence),
            "cancelled_tool_attempts": sum(
                observed.cancelled for observed in self._observed_tool_evidence
            ),
            "unbound_tool_attempts": self._unbound_tool_attempt_count(),
            "tool_order_ok": self._tool_order_ok(),
            "canonical_db_truth": self._canonical_db_truth,
            "candidate_invalid_reason": self._candidate_invalid_reason,
            "candidate_invalid_action_id": self._candidate_invalid_action_id,
            "nodes": node_rows,
        }


__all__ = [
    "AffectiveState",
    "CallerAction",
    "ObservedToolEvidence",
    "SimulatorState",
    "SimulatorStateMachine",
]
