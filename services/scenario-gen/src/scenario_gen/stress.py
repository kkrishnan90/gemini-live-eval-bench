"""Task 8.7 — pipeline stage 8: frontier stress test (text-only solve).

A stress-test text model solves each scenario over text with the REAL mock executor
(audio bypassed): the system prompt casts it as the agent, tools are rendered
as JSON, and each step it emits one structured action
(``{action: call|respond|done, tool, args_json, message}``). Tool calls
execute against a per-model copy of the scenario DB; results are fed back.

``passed`` = Task Completion (canonical hash match vs ground truth) on ANY
model in the list — every pooled scenario is provably solvable on clean text,
so audio-run failures are attributable to the agent/audio, not the scenario.

The full transcript is recorded via ``transcript_sink`` for the review UI.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any

from eval_mocks import MockTool, MockToolExecutor, ScenarioDB, task_completion
from eval_schemas import Scenario, StressTestResult

from .llm import DEFAULT_REVIEW_MODEL, LLM_TIMEOUT_S, generate_json

STRESS_STAGE_MARKER = "STAGE: frontier-stress-test"

MAX_STEPS = 15

_ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string", "description": "Think before acting."},
        "action": {"type": "string", "enum": ["call", "respond", "done"]},
        "tool": {"type": "string", "description": "Tool name when action == call, else empty."},
        "args_json": {"type": "string", "description": "JSON object string of tool args."},
        "message": {"type": "string", "description": "Reply text when action == respond."},
    },
    "required": ["rationale", "action", "tool", "args_json", "message"],
}

#: transcript sink: (model_id, transcript entries) -> optional URI for the UI.
TranscriptSink = Callable[[str, list[dict[str, Any]]], str | None]


def _render_tools(toolset: list[MockTool]) -> str:
    return json.dumps(
        [
            {"name": t.name, "description": t.description, "parameters": t.parameters_schema}
            for t in toolset
        ],
        indent=2,
    )


def _system_prompt(scenario: Scenario, toolset: list[MockTool]) -> str:
    return (
        f"{STRESS_STAGE_MARKER}\n"
        "You are a customer-service AGENT being stress-tested on a text transcript "
        "of a voice call. Solve the caller's task by calling tools; the caller's goal "
        "and decision rules are given verbatim (this is a solvability probe, not a "
        "dialogue test). Rules:\n"
        "- One action per turn: 'call' executes a tool, 'respond' speaks to the "
        "caller, 'done' ends the call when the task is fully resolved (or correctly "
        "refused for policy-violating requests).\n"
        "- Use ONLY the declared tools; args must be a JSON object string.\n"
        "- Perform every required backend change before 'done'; make no writes the "
        "task does not require.\n\n"
        f"Declared tools (JSON):\n{_render_tools(toolset)}"
    )


def _initial_user(scenario: Scenario) -> str:
    tree = (
        "\n".join(f"- if {n.condition}: {n.action}" for n in scenario.decision_tree)
        or "(no branches)"
    )
    return (
        f"CALLER GOAL:\n{scenario.user_goal}\n\n"
        f"CALLER DECISION RULES:\n{tree}\n\n"
        "Begin. Emit your first action."
    )


async def stress_test(
    client: Any,
    scenario: Scenario,
    toolset: list[MockTool],
    *,
    models: list[str] | None = None,
    max_steps: int = MAX_STEPS,
    ignore_fields: Iterable[str] = (),
    timeout_s: float = LLM_TIMEOUT_S,
    transcript_sink: TranscriptSink | None = None,
) -> StressTestResult:
    """Text-only solve; passed iff ANY model reaches the ground-truth hash."""
    models = models or [DEFAULT_REVIEW_MODEL]
    system = _system_prompt(scenario, toolset)
    notes: list[str] = []
    transcript_uri: str | None = None

    for model in models:
        db = ScenarioDB(scenario, ignore_fields=ignore_fields)
        executor = MockToolExecutor(toolset, db, scenario)
        transcript: list[dict[str, Any]] = [{"role": "user", "text": _initial_user(scenario)}]
        steps = 0
        try:
            while steps < max_steps:
                steps += 1
                convo = "\n\n".join(f"[{e['role']}] {e['text']}" for e in transcript)
                parsed = await generate_json(
                    client,
                    model=model,
                    system=system,
                    user=convo,
                    schema=_ACTION_SCHEMA,
                    temperature=0.0,
                    timeout_s=timeout_s,
                )
                action = parsed.get("action", "respond")
                transcript.append({"role": "agent", "text": json.dumps(parsed)})
                if action == "done":
                    break
                if action == "call":
                    name = parsed.get("tool", "")
                    try:
                        args = json.loads(parsed.get("args_json") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    result = await executor.execute(f"stress-{model}-{steps}", name, args)
                    transcript.append(
                        {"role": "user", "text": f"TOOL RESULT {name}: {json.dumps(result)}"}
                    )
                else:  # respond: no user simulator on this leg; nudge it onward
                    transcript.append(
                        {
                            "role": "user",
                            "text": "(caller acknowledges per the goal/decision rules; continue)",
                        }
                    )
        except Exception as exc:  # noqa: BLE001 - one model failing must not sink others
            notes.append(f"{model}: aborted after {steps} step(s): {type(exc).__name__}: {exc}")
            transcript.append({"role": "system", "text": f"aborted: {exc}"})

        completed = task_completion(db, scenario.ground_truth_db) == 1
        summary = executor.validity_summary()
        notes.append(
            f"{model}: {'PASS' if completed else 'FAIL'} in {steps} step(s), "
            f"{summary['total']} tool call(s), valid_ratio={summary['valid_ratio']:.2f}"
        )
        if transcript_sink is not None:
            uri = transcript_sink(model, transcript)
            if uri and (completed or transcript_uri is None):
                transcript_uri = uri
        if completed:
            return StressTestResult(
                model=model, passed=True, transcript_uri=transcript_uri, notes="; ".join(notes)
            )

    return StressTestResult(
        model=models[-1], passed=False, transcript_uri=transcript_uri, notes="; ".join(notes)
    )
