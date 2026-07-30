"""Replayable metrics runner over a frozen artifact bundle (spec §12.2 point 5).

Deterministic metrics are pure functions over stored trial artifacts, so any
past trial can be re-scored after a metric fix — raw artifacts are the source
of truth. This module loads one artifact directory (the shape written by the
live runner, e.g. ``artifacts/live-trial-5/``)::

    bus_events.jsonl    required — playout-time truth
    audit_log.jsonl     required — session-API truth
    completion.json     optional — Task Completion report (passed through)
    trial_result.json   optional — trial record (resumed flag, executor
                        tool-validity summary)

and computes every deterministic metric it has evidence for. Anything that
needs external input keeps an honest ``None``: WER needs an independent ASR
transcript list, Authentication Success needs the scenario.

Determinism contract (§12.3): ``TrialMetrics.to_dict()`` is JSON-stable —
floats rounded to 6 decimals (killing accumulation drift and ``-0.0``),
``to_json()`` emits sorted keys, and :func:`replay_is_deterministic` proves
byte-identity by running the whole pipeline twice.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .auth import authentication_success
from .latency import latency_report
from .toolvalidity import tool_call_validity
from .trace import build_trace, load_audit_events, load_bus_events
from .turntaking import turn_taking
from .wer import transcript_divergence

__all__ = ["TrialMetrics", "replay_is_deterministic", "replay_trial"]


def _round6(obj: Any) -> Any:
    """Recursively round floats to 6 decimals (and normalize -0.0 to 0.0)."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return round(obj, 6) + 0.0
    if isinstance(obj, dict):
        return {k: _round6(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_round6(v) for v in obj]
    return obj


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class TrialMetrics:
    """All deterministic metrics of one trial, replayed from artifacts."""

    trial_id: str
    resumed: bool
    turn_taking: dict[str, Any]
    latency: dict[str, Any]
    tool_call_validity: dict[str, Any]
    wer: dict[str, Any] | None  # None unless an independent ASR reference was provided
    auth: dict[str, Any] | None  # None unless the scenario was provided
    completion: dict[str, Any] | None  # passthrough of completion.json, if present

    def to_dict(self) -> dict[str, Any]:
        """JSON-stable dict: floats rounded to 6 decimals, plain types only."""
        return _round6(
            {
                "trial_id": self.trial_id,
                "resumed": self.resumed,
                "turn_taking": self.turn_taking,
                "latency": self.latency,
                "tool_call_validity": self.tool_call_validity,
                "wer": self.wer,
                "auth": self.auth,
                "completion": self.completion,
            }
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def replay_trial(
    artifacts_dir: str | Path,
    *,
    scenario: Any = None,
    executor_summary: dict[str, Any] | None = None,
    write_tools: frozenset[str] | set[str] = frozenset(),
    reference_texts: list[str] | None = None,
) -> TrialMetrics:
    """Recompute every deterministic metric from a stored artifact bundle.

    ``executor_summary`` (the executor's validity_summary) takes precedence
    for Tool Call Validity; else the trial record's ``tool_validity`` is
    used if ``trial_result.json`` exists; else the classification is rebuilt
    from audit rows alone.
    """
    directory = Path(artifacts_dir)
    bus_events = load_bus_events(directory / "bus_events.jsonl")
    audit_events = load_audit_events(directory / "audit_log.jsonl")
    trace = build_trace(bus_events, audit_events)

    trial_result = _load_json(directory / "trial_result.json") or {}
    resumed = bool(trial_result.get("resumed", False))
    summary = (
        executor_summary if executor_summary is not None else trial_result.get("tool_validity")
    )

    return TrialMetrics(
        trial_id=directory.name,
        resumed=resumed,
        turn_taking=turn_taking(trace).to_dict(),
        latency=latency_report(trace, audit_events, resumed=resumed).to_dict(),
        tool_call_validity=tool_call_validity(audit_events, summary),
        wer=(
            transcript_divergence(trace, reference_texts) if reference_texts is not None else None
        ),
        auth=(
            authentication_success(audit_events, scenario, write_tools=frozenset(write_tools))
            if scenario is not None
            else None
        ),
        completion=_load_json(directory / "completion.json"),
    )


def replay_is_deterministic(artifacts_dir: str | Path, **kwargs: Any) -> bool:
    """§12.3 replay determinism: run the full pipeline twice, byte-compare JSON."""
    first = replay_trial(artifacts_dir, **kwargs).to_json().encode()
    second = replay_trial(artifacts_dir, **kwargs).to_json().encode()
    return first == second
