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

import re
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from eval_evidence import MAX_AUDIT_EXCERPT_CHARS, match_speech_predicate
from eval_schemas.scenario import (
    AgentSpeechPredicate,
    AgentTextPredicate,
    DecisionNode,
    Scenario,
    ToolResultPredicate,
)
from eval_schemas.simulator_config import SimulatorConfig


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
        self._agent_text_predicates: dict[str, tuple[AgentTextPredicate, ...]] = {
            node.node_id: tuple(node.required_agent_text) for node in nodes
        }
        self._agent_speech_predicates: dict[str, tuple[AgentSpeechPredicate, ...]] = {
            node.node_id: tuple(node.required_agent_speech) for node in nodes
        }
        self._tool_results: dict[str, tuple[str, dict[str, Any]]] = {}
        self._tool_result_sequences: dict[str, int] = {}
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
    def _two_phase_agent_evidence(self) -> bool:
        return self._condition_evidence_mode != "legacy_unclassified"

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
    ) -> None:
        """Record one real response produced for the evaluated agent."""
        self._evidence_sequence += 1
        self._tool_results[tool_call_id] = (tool_name, dict(result))
        self._tool_result_sequences[tool_call_id] = self._evidence_sequence

    def cancel_tool_results(self, tool_call_ids: list[str]) -> None:
        """Revoke evidence when Vertex cancels the corresponding tool call."""
        for tool_call_id in tool_call_ids:
            self._tool_results.pop(tool_call_id, None)
            self._tool_result_sequences.pop(tool_call_id, None)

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
        text_predicates = self._agent_text_predicates.get(current.action_id, ())
        speech_predicates = self._agent_speech_predicates.get(current.action_id, ())
        node = self._nodes_by_id.get(current.action_id)
        if current.terminal and self._terminal_required_tools:
            tool_ok = all(
                self._successful_tool_seen(name) for name in self._terminal_required_tools
            )
            spoken_after = self._agent_spoke_after_tool_names(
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

        if not tool_predicates and not text_predicates:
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
        tool_ok = all(self._predicate_satisfied(predicate) for predicate in tool_predicates)
        text_ok = all(self._text_predicate_satisfied(predicate) for predicate in text_predicates)
        speech_ok, matched_variants, excerpt = self._speech_predicates_satisfied(speech_predicates)
        spoken_after = (
            self._agent_spoke_after_tool_predicates(tool_predicates) if tool_predicates else True
        )
        return self._decision(
            tool_ok and text_ok and speech_ok and spoken_after,
            "evaluated_agent_evidence",
            predicate_ids=tuple(predicate.predicate_id for predicate in speech_predicates),
            matched_variant_ids=matched_variants,
            excerpt=excerpt,
        )

    def _speech_predicates_satisfied(
        self,
        predicates: tuple[AgentSpeechPredicate, ...],
    ) -> tuple[bool, tuple[str, ...], str]:
        """Match each predicate within one heard turn; never concatenate turns."""

        if not predicates:
            return True, (), ""
        relevant_turns = self._agent_turns[self._current_action_agent_turn_start :]
        matched_variants: list[str] = []
        excerpts: list[str] = []
        for predicate in predicates:
            matched = None
            matched_turn = ""
            for turn in relevant_turns:
                result = match_speech_predicate(turn, predicate)
                if result.matched:
                    matched = result
                    matched_turn = turn
                    break
            if matched is None:
                return (
                    False,
                    tuple(matched_variants),
                    (self._redact_audit_excerpt(relevant_turns[-1]) if relevant_turns else ""),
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
    ) -> tuple[bool, str]:
        node = self._nodes_by_id.get(self.current_action.action_id)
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
            pairing_anomalies=self.state.pairing_anomalies,
        )
        return authorized, source

    def _successful_tool_seen(self, required_name: str) -> bool:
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

    def _predicate_satisfied(self, predicate: ToolResultPredicate) -> bool:
        for tool_name, result in self._tool_results.values():
            if tool_name != predicate.tool_name or "error" in result:
                continue
            if predicate.result_path is None:
                return True
            value: Any = result
            found = True
            for part in predicate.result_path.split("."):
                if not isinstance(value, dict) or part not in value:
                    found = False
                    break
                value = value[part]
            if found and value == predicate.expected_value:
                return True
        return False

    def _agent_spoke_after_tool_predicates(
        self, predicates: tuple[ToolResultPredicate, ...]
    ) -> bool:
        required_sequences: list[int] = []
        for predicate in predicates:
            matches = [
                self._tool_result_sequences[call_id]
                for call_id, (tool_name, result) in self._tool_results.items()
                if tool_name == predicate.tool_name
                and "error" not in result
                and self._result_matches_predicate(result, predicate)
            ]
            if not matches:
                return False
            required_sequences.append(max(matches))
        return self._agent_spoke_after_sequence(max(required_sequences))

    def _agent_spoke_after_tool_names(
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

    @staticmethod
    def _result_matches_predicate(result: dict[str, Any], predicate: ToolResultPredicate) -> bool:
        if predicate.result_path is None:
            return True
        value: Any = result
        for part in predicate.result_path.split("."):
            if not isinstance(value, dict) or part not in value:
                return False
            value = value[part]
        return value == predicate.expected_value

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
        return self.current_action

    def end_call(self, reason: str) -> None:
        self.state.ended = True
        self.state.end_reason = reason

    def snapshot(self) -> dict[str, Any]:
        return {
            **asdict(self.state),
            "current_action": self.current_action.payload(),
            "observed_tool_results": [
                {"tool_call_id": call_id, "tool_name": name, "result": result}
                for call_id, (name, result) in self._tool_results.items()
            ],
            "observed_agent_turns": list(self._agent_turns),
            "condition_evidence": self.evidence_summary(),
        }

    def evidence_summary(self) -> dict[str, int | str]:
        """Small candidate-grade observability block persisted with results."""

        return {
            "mode": self._condition_evidence_mode,
            "committed_agent_turns": len(self._agent_turns),
            "pending_agent_turns": len(self._finished_agent_turns),
            "pairing_anomalies": self.state.pairing_anomalies,
            "discarded_agent_turns": self.state.discarded_agent_turns,
        }


__all__ = ["CallerAction", "SimulatorState", "SimulatorStateMachine"]
