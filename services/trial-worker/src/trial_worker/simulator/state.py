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

from dataclasses import asdict, dataclass, field
from typing import Any

from eval_schemas.scenario import (
    AgentTextPredicate,
    DecisionNode,
    Scenario,
    ToolResultPredicate,
)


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


def _ordered_nodes(nodes: list[DecisionNode]) -> list[DecisionNode]:
    ordered: list[DecisionNode] = []
    for node in nodes:
        ordered.append(node)
        ordered.extend(_ordered_nodes(node.children))
    return ordered


class SimulatorStateMachine:
    """Expose one action at a time and advance only after spoken completion."""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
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
            for node in _ordered_nodes(scenario.decision_tree)
        )
        self._tool_predicates: dict[str, tuple[ToolResultPredicate, ...]] = {
            node.node_id: tuple(node.required_tool_results)
            for node in _ordered_nodes(scenario.decision_tree)
        }
        self._agent_text_predicates: dict[str, tuple[AgentTextPredicate, ...]] = {
            node.node_id: tuple(node.required_agent_text)
            for node in _ordered_nodes(scenario.decision_tree)
        }
        self._tool_results: dict[str, tuple[str, dict[str, Any]]] = {}
        self._tool_result_sequences: dict[str, int] = {}
        self._agent_text_buffer: list[str] = []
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
        """Capture evaluated-agent transcription one completed turn at a time."""
        if text:
            self._agent_text_buffer.append(text)
        if finished and self._agent_text_buffer:
            self._evidence_sequence += 1
            self._agent_turns.append("".join(self._agent_text_buffer).strip())
            self._agent_turn_sequences.append(self._evidence_sequence)
            self._agent_text_buffer.clear()

    def authorize_current_condition(self, model_claim: bool) -> tuple[bool, str]:
        """Resolve the current condition from harness evidence when declared."""
        current = self.current_action
        if current.action_id == "opening":
            return True, "structural_opening"
        tool_predicates = self._tool_predicates.get(current.action_id, ())
        text_predicates = self._agent_text_predicates.get(current.action_id, ())
        if current.terminal and self._terminal_required_tools:
            tool_ok = all(
                self._successful_tool_seen(name) for name in self._terminal_required_tools
            )
            spoken_after = self._agent_spoke_after_tool_names(
                self._terminal_required_tools,
                scope_current_action=False,
            )
            return tool_ok and spoken_after, "evaluated_agent_required_tools_and_audio"
        if not tool_predicates and not text_predicates:
            return model_claim, "caller_audio_claim"
        tool_ok = all(self._predicate_satisfied(predicate) for predicate in tool_predicates)
        text_ok = all(self._text_predicate_satisfied(predicate) for predicate in text_predicates)
        spoken_after = (
            self._agent_spoke_after_tool_predicates(tool_predicates) if tool_predicates else True
        )
        return tool_ok and text_ok and spoken_after, "evaluated_agent_evidence"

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
        }


__all__ = ["CallerAction", "SimulatorState", "SimulatorStateMachine"]
