"""Task 8.1 — input-contract intake: validation + tool-naming lint (spec §4.3).

``validate_input_contract`` parses the onboarding wizard's JSON into the
:class:`eval_schemas.UseCase` model and converts pydantic's error soup into a
friendly, path-first error list.

``lint_tool_names`` implements the §4.3 tool-naming lint: field experience
with Live agents shows overly concrete, action-suggestive tool names
(``take_photo``) get invoked greedily on noise or off-topic utterances;
abstracting the name (``hardware_directive``) and moving semantics into
enums/description dropped spurious calls from ~99% to ~1% in one production
deployment. Findings are advisory (info|warn) — they never block intake.
"""

from __future__ import annotations

import re
from typing import Any

from eval_schemas import ToolDef, UseCase
from pydantic import ValidationError

from .models import LintFinding

#: Imperative / physical-action leading verbs (verb-first heuristic).
IMPERATIVE_VERBS: frozenset[str] = frozenset(
    {
        "take",
        "click",
        "send",
        "open",
        "delete",
        "start",
        "stop",
        "capture",
        "call",
        "dial",
        "play",
        "record",
    }
)

#: Hardware-ish suffix patterns that indicate a physical device action.
_HARDWARE_PATTERN = re.compile(r"_(photo|picture|camera)s?($|_)")

#: Names too short/vague to disambiguate intent.
GENERIC_NAMES: frozenset[str] = frozenset({"run", "do", "go", "act", "exec"})
GENERIC_MIN_LEN = 6

_GREEDY_RATIONALE = (
    "Action-suggestive tool names trigger greedy tool-calling: the Live model "
    "invokes them on noise or off-topic utterances (~99% spurious calls observed "
    "in production before abstraction, ~1% after). Abstract the name and move the "
    "action semantics into an enum parameter + description, then A/B both configs "
    "(Tool Call Validity diagnostic, §9.7)."
)


class InputContractError(ValueError):
    """Raised on an invalid §4.3 contract; ``errors`` is the friendly list."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("invalid input contract:\n- " + "\n- ".join(errors))


def validate_input_contract(raw: dict[str, Any]) -> UseCase:
    """Parse the onboarding JSON into :class:`UseCase`, with readable errors."""
    if not isinstance(raw, dict):
        raise InputContractError(["input contract must be a JSON object"])
    try:
        return UseCase.model_validate(raw)
    except ValidationError as exc:
        friendly = [_friendly(err) for err in exc.errors()]
        raise InputContractError(friendly) from exc


def _friendly(err: dict[str, Any]) -> str:
    path = ".".join(str(p) for p in err.get("loc", ())) or "(root)"
    msg = err.get("msg", "invalid value")
    hints = {
        "missing": "field is required",
        "extra_forbidden": "unknown field (typo? the contract is strict)",
    }
    msg = hints.get(err.get("type", ""), msg)
    return f"{path}: {msg}"


def _suggest_abstraction(name: str, verb: str | None) -> str:
    """Suggest an abstracted variant name (take_photo -> hardware_directive)."""
    if _HARDWARE_PATTERN.search(f"_{name}_") or _HARDWARE_PATTERN.search(name):
        return "hardware_directive"
    remainder = name
    if verb and name.startswith(verb + "_"):
        remainder = name[len(verb) + 1 :]
    elif verb and name == verb:
        remainder = ""
    remainder = remainder.strip("_")
    return f"{remainder}_directive" if remainder else "action_directive"


def lint_tool_names(tools: list[ToolDef]) -> list[LintFinding]:
    """Flag imperative/physical-action and overly generic tool names."""
    findings: list[LintFinding] = []
    for tool in tools:
        name = tool.name.strip().lower()
        parts = name.split("_")
        leading_verb = parts[0] if parts else ""
        imperative = leading_verb in IMPERATIVE_VERBS
        hardware = bool(_HARDWARE_PATTERN.search(f"_{name}"))

        if imperative or hardware:
            verb = leading_verb if imperative else None
            suggestion = _suggest_abstraction(name, verb)
            what = (
                f"leads with the imperative action verb {leading_verb!r}"
                if imperative
                else "names a physical device action"
            )
            findings.append(
                LintFinding(
                    tool_name=tool.name,
                    severity="warn",
                    code="imperative_action_name",
                    message=(
                        f"tool name {tool.name!r} {what}; consider testing an "
                        f"abstracted variant such as {suggestion!r} as a second agent_config"
                    ),
                    suggestion=suggestion,
                    rationale=_GREEDY_RATIONALE,
                )
            )

        if name in GENERIC_NAMES or len(name) < GENERIC_MIN_LEN:
            findings.append(
                LintFinding(
                    tool_name=tool.name,
                    severity="info",
                    code="generic_name",
                    message=(
                        f"tool name {tool.name!r} is overly generic "
                        f"(short or in {sorted(GENERIC_NAMES)}); the model cannot infer "
                        "when to call it, which encourages greedy tool-calling"
                    ),
                    suggestion=None,
                    rationale=_GREEDY_RATIONALE,
                )
            )
    return findings
