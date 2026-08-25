"""Task 8.3 — pipeline stage 3: SyGra-style joint generation.

Per scenario, ONE structured-output call produces goal + decision tree +
persona + initial DB + expected final DB + expected tool calls as a single
consistent object. Generating these independently produces silent
inconsistencies (a flight number in the goal that doesn't exist in the DB
corrupts the evaluation signal in ways no judge will catch) — spec §6.1.

Vertex structured output requires closed object schemas, so the two free-form
DBs travel as JSON strings (``initial_db_json`` / ``ground_truth_db_json``)
and are parsed post-hoc; the whole object is then coerced into
``eval_schemas.Scenario`` and validated as a unit.
"""

from __future__ import annotations

import json
import re
from typing import Any

from eval_schemas import (
    EntitySpec,
    Scenario,
    ToolDef,
    UseCase,
)

from .evidence_authoring import (
    DECISION_NODE_SCHEMA,
    EXPECTED_TOOL_CALL_SCHEMA,
    coerce_decision_node,
    coerce_expected_tool_call,
)
from .llm import DEFAULT_BRAIN_MODEL, LLM_TIMEOUT_S, generate_json, parse_json_field
from .models import BUILTIN_PERSONA_IDS, Workflow

JOINTGEN_STAGE_MARKER = "STAGE: joint-generation"

_SCENARIO_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string", "description": "Design notes before the object."},
        "user_goal": {
            "type": "string",
            "description": (
                "Second-person caller goal with explicit constraints and every "
                "entity value spelled out verbatim."
            ),
        },
        "persona_id": {"type": "string", "enum": list(BUILTIN_PERSONA_IDS)},
        "decision_tree": {
            "type": "array",
            "description": "Resolve every choice with machine-verifiable condition evidence.",
            "items": DECISION_NODE_SCHEMA,
        },
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string"},
                    "value": {"type": "string"},
                    "spoken_style": {"type": "string"},
                },
                "required": ["type", "value", "spoken_style"],
            },
        },
        "initial_db_json": {
            "type": "string",
            "description": (
                "JSON object string: {collection: {record_id: {field: value}}}. "
                "Every entity value referenced in the goal MUST exist here."
            ),
        },
        "ground_truth_db_json": {
            "type": "string",
            "description": (
                "JSON object string: the DB after correct resolution, reachable from "
                "initial_db_json by executing exactly the required expected_tool_calls."
            ),
        },
        "expected_tool_calls": {
            "type": "array",
            "items": EXPECTED_TOOL_CALL_SCHEMA,
        },
    },
    "required": [
        "rationale",
        "user_goal",
        "persona_id",
        "decision_tree",
        "entities",
        "initial_db_json",
        "ground_truth_db_json",
        "expected_tool_calls",
    ],
}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "scenario"


def entity_count_for_stress(entity_stress: float) -> int:
    """Difficulty dial -> number of stressed entity instances requested."""
    stress = min(max(entity_stress, 0.0), 1.0)
    return max(1, 1 + round(stress * 5))


async def generate_scenario(
    client: Any,
    use_case: UseCase,
    workflow: Workflow,
    *,
    entity_stress: float,
    seed: int,
    tools: list[ToolDef] | None = None,
    validation_feedback: str | None = None,
    model: str = DEFAULT_BRAIN_MODEL,
    timeout_s: float = LLM_TIMEOUT_S,
) -> Scenario:
    """One joint-generation call -> a coerced single-intent ``Scenario``.

    ``tools``: declared tool definitions; their parameter schemas are rendered
    into the prompt so ``expected_tool_calls`` args use the exact declared
    argument names (a live failure mode otherwise: invented arg names fail the
    reachability check).
    """
    n_entities = entity_count_for_stress(entity_stress)
    entity_specs = (
        "\n".join(
            f"- {e.name}: pattern {e.pattern or 'free-form'}"
            f" (spoken {e.spoken_style or 'naturally'})"
            for e in use_case.use_case.entity_types
        )
        or "- infer alphanumeric entity types from the tools (codes, IDs, amounts, dates)"
    )
    tools_hint = ", ".join(workflow.tool_sequence) or "(none)"
    in_workflow = [t for t in tools or [] if t.name in set(workflow.tool_sequence)]
    tool_schemas = (
        json.dumps(
            [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in in_workflow],
            indent=2,
        )
        if in_workflow
        else "(schemas not provided; use plausible argument names)"
    )
    system = (
        f"{JOINTGEN_STAGE_MARKER}\n"
        "You are the joint-generation stage of an evaluation-scenario generator for a "
        "voice agent. Produce ONE fully consistent scenario object for the given "
        "workflow: user goal, decision tree, persona, initial DB, ground-truth DB and "
        "expected tool calls. Hard rules:\n"
        "1. Every entity value mentioned in the goal or decision tree exists verbatim "
        "in the initial DB (as a record id, key or field value). DB format: JSON object "
        "mapping collection names (e.g. 'policyholders', 'policies', 'riders', 'orders', 'menu') "
        "to record objects keyed by their primary ID (e.g. policy_number, rider_id, order_id). "
        "All fields needed for verification or tool execution (e.g. 'dob' in policyholders, "
        "'mobile_last4' in riders) must exist in the initial DB record.\n"
        "2. The ground-truth DB is EXACTLY the initial DB after executing the required "
        "expected tool calls in order — no extra or missing fields.\n"
        "3. The decision tree is total: every node has a non-empty condition and a "
        "non-empty action, so repeated trials are comparable.\n"
        f"4. Include at least {n_entities} distinct alphanumeric entity instances "
        "matching the declared patterns (speech-fidelity failures concentrate on "
        "alphanumerics; density is the difficulty dial).\n"
        "5. Use only the workflow's tools in expected_tool_calls; args must use the "
        "EXACT argument names from the tool parameter schemas and reference records "
        "in the initial DB (invented arg names fail schema validation).\n"
        "6. Give every expected call a unique expectation_id. Every required call "
        "must have an exact required_tool_results predicate on a tool_fulfillment "
        "node: same expectation_id/tool name, a stable dot-separated result_path, "
        "and the exact JSON value expected from the real mock. Never use tool name "
        "alone as success evidence.\n"
        "7. Classify each decision node. Use speech_prompt only when the condition is "
        "an agent request or other speech act that must happen before the caller's "
        "next action; author bounded multilingual concepts from CONDITION only, never "
        "from caller action or entity values. Each required concept should use short, "
        "modular keyphrases (1-4 words per variant, e.g. variants: ['how can i help', "
        "'how may i assist', 'kya madad kar sakta hoon']), NOT long rigid full-sentence paragraphs, "
        "so natural live agent speech variations match reliably. Use tool_fulfillment for observed "
        "tool outcomes/attempts. Speech prompts carry no tool predicates.\n"
        "8. HARD RULE — Speech predicate variants MUST NEVER contain any entity value "
        "(e.g., specific item names, sizes, toppings, times, prices, account IDs, phone "
        "numbers, addresses). Variants check conversational concepts (e.g. 'Can I confirm "
        "your order?', 'What size would you like?'), NOT dynamic slot values. Any variant "
        "containing an entity value causes deterministic rejection (entity_value_leakage).\n"
        "9. HARD RULE — every AgentSpeechPredicate MUST include at least one "
        "forbidden_cues entry (phrases the agent must NOT say on this path — e.g. "
        'refusal lines such as "I can\'t", "I\'m unable to", "that\'s against policy") '
        "or at least one negation_cues entry. Predicates without either are "
        "deterministically rejected; never emit a bare predicate.\n"
        "10. Speech predicates use bounded Devanagari, Romanized-Hindi, and English "
        "variants. Do not emit regular expressions. "
        "IDs must be unique and stable. A deliberate expected tool failure is optional "
        "(required=false) and uses a tool-attempt predicate with outcome=error; never "
        "mislabel it as successful fulfillment.\n"
        "11. Declare every tool call shape the agent is allowed to make. Required "
        "calls use required=true; tolerated extra reads or writes use required=false. "
        "Any undeclared name/argument shape is terminal-blocking in harness-evidence-v1, "
        "even when the provider later cancels it. Do not rely on harmless undeclared reads.\n"
        "Respond with JSON exactly matching the response schema, rationale first."
    )
    feedback = (
        "\n\nThe previous attempt failed deterministic validation. Correct every issue "
        "below in this attempt; do not repeat the same DB shape or tool-call error:\n"
        f"{validation_feedback[:4000]}"
        if validation_feedback
        else ""
    )
    if validation_feedback and "missing_polarity_guard" in validation_feedback:
        feedback += (
            "\n\nPolarity guard fix (missing_polarity_guard): every flagged "
            "AgentSpeechPredicate MUST gain, on that exact predicate_id, at least one "
            'forbidden_cues entry (e.g. "I can\'t", "I\'m unable to", "that\'s against '
            'policy") or at least one negation_cues entry. Re-emit each flagged '
            "predicate with those arrays populated; predicates without either are "
            "deterministically rejected."
        )
    if validation_feedback and "entity_value_leakage" in validation_feedback:
        feedback += (
            "\n\nEntity leakage fix (entity_value_leakage): Remove all specific scenario "
            "entity values (e.g. specific sizes, toppings, prices, item names, account numbers, "
            "dates, addresses) from AgentSpeechPredicate variants. Author abstract conversational "
            "phrases only (e.g. 'Your order is placed' instead of 'Your large pizza with pepperoni is placed')."
        )
    if validation_feedback and "ambiguous_speech_predicates" in validation_feedback:
        feedback += (
            "\n\nAmbiguity fix (ambiguous_speech_predicates): Ensure different decision nodes "
            "have mutually distinct, non-overlapping speech concepts and variants that cannot "
            "match the same synthetic utterance."
        )
    if validation_feedback and "result_path_not_found" in validation_feedback:
        feedback += (
            "\n\nResult path fix (result_path_not_found): Set result_path in required_tool_results "
            "to one of the actual available keys returned by the tool (e.g. 'verified', 'auth_tier', 'order_id', "
            "'claim_id', 'policy_number') and set expected_value to its exact returned JSON value."
        )
    user = (
        f"Use case: {use_case.use_case.name}\n"
        f"Overview:\n{use_case.use_case.overview}\n\n"
        f"Workflow: {workflow.name} — {workflow.intent}\n"
        f"Tool sequence: {tools_hint}\n"
        f"Tool parameter schemas:\n{tool_schemas}\n"
        f"Entities touched: {', '.join(workflow.entities_touched) or '(any declared)'}\n\n"
        f"Declared entity types:\n{entity_specs}\n\n"
        f"Variation seed: {seed} (vary names/ids/values across seeds)."
        f"{feedback}"
    )
    parsed = await generate_json(
        client,
        model=model,
        system=system,
        user=user,
        schema=_SCENARIO_SCHEMA,
        seed=seed,
        timeout_s=timeout_s,
    )
    return coerce_scenario(parsed, use_case=use_case, workflow=workflow, seed=seed)


def coerce_scenario(
    parsed: dict[str, Any],
    *,
    use_case: UseCase,
    workflow: Workflow,
    seed: int,
) -> Scenario:
    """Coerce a raw joint-generation payload into ``eval_schemas.Scenario``."""
    initial_db = parse_json_field(parsed.get("initial_db_json", "{}"), "initial_db_json")
    ground_truth_db = parse_json_field(
        parsed.get("ground_truth_db_json", "{}"), "ground_truth_db_json"
    )
    persona_id = parsed.get("persona_id") or "persona-standard"
    if persona_id not in BUILTIN_PERSONA_IDS:
        persona_id = "persona-standard"
    decision_tree = [
        coerce_decision_node(n, fallback_id=f"node-{i}")
        for i, n in enumerate(parsed.get("decision_tree", []))
    ]
    entities = [
        EntitySpec(
            type=str(e.get("type", "entity")),
            value=str(e.get("value", "")),
            spoken_style=(e.get("spoken_style") or None),
        )
        for e in parsed.get("entities", [])
    ]
    expected_tool_calls = [
        coerce_expected_tool_call(c, fallback_order=i)
        for i, c in enumerate(parsed.get("expected_tool_calls", []))
    ]
    domain = _slug(use_case.use_case.name)
    return Scenario(
        scenario_id=f"{domain}-{_slug(workflow.name)}-{seed:03d}",
        domain=domain,
        intent_type="single",
        user_goal=str(parsed.get("user_goal", "")),
        decision_tree=decision_tree,
        persona_id=persona_id,
        entities=entities,
        initial_db=initial_db,
        ground_truth_db=ground_truth_db,
        expected_tool_calls=expected_tool_calls,
    )
