"""The §8 validation gate: three stages, cheapest first, short-circuit.

Stage 1 (free, deterministic): :func:`eval_gate.valid_end.check_valid_end`.
Stage 2 (LLM): Behavioral Fidelity judge over the §7.5 conversation trace.
Stage 3 (LALM): User Speech Fidelity judge per user turn, on the simulator's
pre-perturbation ``user_dry.wav`` when present (legacy fallback: ``user.wav``),
sliced by the bus ``user_speech_start``/``user_speech_end`` timestamps.

Any failure ⇒ ``GateReport(verdict="rerun", stage, detail)`` and later stages
never run (no judge tokens are spent on invalid samples). All-pass ⇒
``verdict="score"``. A stage-1 *agent-never-responded* outcome also proceeds
to scoring (``agent_failure=True``) — but skips stages 2/3, since there is no
agent conversation for the judges to assess.

The report is always persisted as ``gate_report.json`` in the artifacts dir.
"""

from __future__ import annotations

import io
import json
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from eval_metrics import build_trace, load_audit_events, load_bus_events
from eval_schemas import Scenario

from .valid_end import GateOutcome, check_valid_end

__all__ = ["GateReport", "WavData", "read_wav", "run_gate", "slice_user_turns"]

GATE_REPORT_FILENAME = "gate_report.json"


# --------------------------------------------------------------------- WAV IO


@dataclass(frozen=True)
class WavData:
    """A decoded mono PCM WAV: params + raw frames."""

    framerate: int
    sampwidth: int
    nchannels: int
    frames: bytes

    @property
    def duration_ms(self) -> float:
        bytes_per_frame = self.sampwidth * self.nchannels
        return len(self.frames) / bytes_per_frame / self.framerate * 1000.0

    def slice_ms(self, start_ms: float, end_ms: float) -> bytes:
        """Return a standalone WAV (bytes) covering ``[start_ms, end_ms)``.

        Bounds are clamped to the recording; the slice is re-wrapped with a
        RIFF header so judges receive a self-describing ``audio/wav`` part.
        """
        bytes_per_frame = self.sampwidth * self.nchannels
        total_frames = len(self.frames) // bytes_per_frame
        f0 = max(0, min(total_frames, round(start_ms / 1000.0 * self.framerate)))
        f1 = max(f0, min(total_frames, round(end_ms / 1000.0 * self.framerate)))
        payload = self.frames[f0 * bytes_per_frame : f1 * bytes_per_frame]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(self.nchannels)
            w.setsampwidth(self.sampwidth)
            w.setframerate(self.framerate)
            w.writeframes(payload)
        return buf.getvalue()


def read_wav(path: Path) -> WavData:
    """Default ``user_wav_reader``: read a whole WAV file into memory."""
    with wave.open(str(path), "rb") as w:
        return WavData(
            framerate=w.getframerate(),
            sampwidth=w.getsampwidth(),
            nchannels=w.getnchannels(),
            frames=w.readframes(w.getnframes()),
        )


# ----------------------------------------------------------------- turn slicing


def slice_user_turns(
    bus_events: list[Any],
    wav: WavData,
    *,
    timeline_origin_ms: float = 0.0,
) -> list[tuple[int, str, bytes, float]]:
    """Per user turn: ``(turn, intended_text, wav_bytes, duration_ms)``.

    Turn audio spans the bus ``user_speech_start`` → ``user_speech_end``
    timestamps. ``timeline_origin_ms`` is the bus timestamp represented by
    WAV sample zero; Live session setup occurs before uplink recording starts,
    so it is usually non-zero. Turns with no intended text (``user_speech``
    event) are noise-only and skipped; so are intended texts whose audio
    segment never opened (nothing to judge).
    """
    intended: dict[int, str] = {}
    segments: dict[int, tuple[float, float | None]] = {}
    open_turn: int | None = None

    for e in bus_events:
        etype = str(getattr(e, "type", "") or (e.get("type") if isinstance(e, dict) else ""))
        if isinstance(e, dict):
            ts, turn, text = e.get("timestamp_ms", 0.0), e.get("turn"), e.get("text")
            extra = e
        else:
            ts, turn, text = e.timestamp_ms, e.turn, e.text
            extra = getattr(e, "__pydantic_extra__", None) or {}
        if etype == "user_speech" and text is not None and turn is not None:
            intended[int(turn)] = str(text)
        elif etype == "user_speech_start":
            hint = extra.get("turn_index", turn)
            open_turn = int(hint) if hint is not None else len(segments) + 1
            segments[open_turn] = (float(ts), None)
        elif etype == "user_speech_end" and open_turn is not None:
            start, _ = segments[open_turn]
            segments[open_turn] = (start, float(ts))
            open_turn = None

    turns: list[tuple[int, str, bytes, float]] = []
    for turn_no in sorted(intended):
        text = intended[turn_no]
        if not text.strip() or turn_no not in segments:
            continue
        start_ms, end_ms = segments[turn_no]
        end_ms = end_ms if end_ms is not None else wav.duration_ms
        relative_start_ms = start_ms - timeline_origin_ms
        relative_end_ms = end_ms - timeline_origin_ms
        turns.append(
            (
                turn_no,
                text,
                wav.slice_ms(relative_start_ms, relative_end_ms),
                end_ms - start_ms,
            )
        )
    return turns


# -------------------------------------------------------------------- report


@dataclass
class GateReport:
    """Outcome of the full §8 gate for one trial."""

    verdict: Literal["score", "rerun"]
    stage: int | None = None  # failing stage (or the deciding stage)
    detail: str = ""
    agent_failure: bool = False  # stage-1 "agent never responded" pass-through
    valid_end: dict[str, str] | None = None
    behavioral_fidelity: dict[str, Any] | None = None
    speech_fidelity: dict[str, Any] | None = None
    instrument_series_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "stage": self.stage,
            "detail": self.detail,
            "agent_failure": self.agent_failure,
            "valid_end": self.valid_end,
            "behavioral_fidelity": self.behavioral_fidelity,
            "speech_fidelity": self.speech_fidelity,
            "instrument_series_key": self.instrument_series_key,
        }


def _render_decision_tree(scenario: Scenario) -> str:
    if not scenario.decision_tree:
        return "(no decision tree)"
    return json.dumps([n.model_dump() for n in scenario.decision_tree], indent=2)


def _render_tools(scenario: Scenario) -> str:
    names = sorted({c.name for c in scenario.expected_tool_calls})
    return ", ".join(names) if names else "(not specified)"


def _persist(artifacts_dir: Path, report: GateReport) -> GateReport:
    path = artifacts_dir / GATE_REPORT_FILENAME
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report


# ----------------------------------------------------------------------- gate


async def run_gate(
    artifacts_dir: str | Path,
    scenario: Scenario,
    *,
    bf_judge: Any,
    usf_judge: Any,
    user_wav_reader: Callable[[Path], WavData] = read_wav,
) -> GateReport:
    """Run the three §8 gate stages over a completed trial's artifacts.

    Args:
        artifacts_dir: directory with ``trial_result.json``,
            ``bus_events.jsonl``, ``audit_log.jsonl`` and ``user.wav``.
        scenario: the trial's scenario (goal / decision tree / tools).
        bf_judge: Behavioral Fidelity judge (``eval_judges.behavioral_fidelity``
            factory product, or a fake) — ``await .judge(goal=..., ...)``.
        usf_judge: User Speech Fidelity judge — ``await .judge_turns(turns)``.
        user_wav_reader: injectable WAV loader (tests pass synthetic audio).
    """
    artifacts_dir = Path(artifacts_dir)
    trial_result = json.loads((artifacts_dir / "trial_result.json").read_text(encoding="utf-8"))
    raw_usage = trial_result.get("usage")
    evidence_usage = raw_usage.get("condition_evidence", {}) if isinstance(raw_usage, dict) else {}
    instrument_series_key = (
        evidence_usage.get("instrument_series_key") if isinstance(evidence_usage, dict) else None
    )

    def report(**kwargs: Any) -> GateReport:
        return GateReport(instrument_series_key=instrument_series_key, **kwargs)

    bus_events = load_bus_events(artifacts_dir / "bus_events.jsonl")
    audit_events = load_audit_events(artifacts_dir / "audit_log.jsonl")

    # Stage 1 — deterministic valid-end check (free).
    outcome: GateOutcome = check_valid_end(
        str(trial_result.get("end_reason", "")), audit_events, bus_events
    )
    valid_end_dict = {"verdict": outcome.verdict, "reason": outcome.reason}
    if outcome.verdict == "rerun":
        return _persist(
            artifacts_dir,
            report(verdict="rerun", stage=1, detail=outcome.reason, valid_end=valid_end_dict),
        )
    if outcome.verdict == "proceed_as_agent_failure":
        return _persist(
            artifacts_dir,
            report(
                verdict="score",
                stage=1,
                detail=outcome.reason,
                agent_failure=True,
                valid_end=valid_end_dict,
            ),
        )

    # Stage 2 — Behavioral Fidelity judges whether the simulator followed its
    # authored decision tree. Use its pre-perturbation bus text for caller
    # turns, not the benchmarked agent's input transcription. The latter is
    # deliberately degraded by noise/codec perturbations and remains the
    # correct source for downstream agent scoring.
    trace = build_trace(bus_events, audit_events, user_text_source="authored")
    bf = await bf_judge.judge(
        goal=scenario.user_goal,
        decision_tree=_render_decision_tree(scenario),
        tools=_render_tools(scenario),
        conversation_trace=trace.to_text(),
    )
    bf_dict = {
        "flags": dict(bf.flags),
        "overall_valid": bool(bf.overall_valid),
        "rationale": bf.rationale,
    }
    if not bf.overall_valid or any(bf.flags.values()):
        flagged = ", ".join(sorted(t for t, v in bf.flags.items() if v)) or "overall_valid=false"
        return _persist(
            artifacts_dir,
            report(
                verdict="rerun",
                stage=2,
                detail=f"behavioral fidelity corruption: {flagged}",
                valid_end=valid_end_dict,
                behavioral_fidelity=bf_dict,
            ),
        )

    # Stage 3 — User Speech Fidelity validates the simulator's rendition, not
    # the deliberately degraded channel presented to the agent under test.
    # Format-v3 artifacts carry both. Legacy trials have only user.wav.
    dry_path = artifacts_dir / "user_dry.wav"
    speech_path = dry_path if dry_path.exists() else artifacts_dir / "user.wav"
    wav = user_wav_reader(speech_path)
    timeline_origin_ms = 0.0
    manifest_path = artifacts_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        stored_origin = manifest.get("channels", {}).get("user", {}).get("timeline_origin_ms")
        if stored_origin is not None:
            timeline_origin_ms = float(stored_origin)
    sliced = slice_user_turns(bus_events, wav, timeline_origin_ms=timeline_origin_ms)
    batch = await usf_judge.judge_turns(
        [(text, [(audio, "audio/wav")]) for _, text, audio, _ in sliced]
    )
    usf_dict = {
        "audio_source": speech_path.name,
        "min_rating": batch.min_rating,
        "per_turn": [
            {"turn": turn_no, "rating": rating.rating, "entity_issues": rating.entity_issues}
            for (turn_no, _, _, _), rating in zip(sliced, batch.per_turn, strict=True)
        ],
    }
    if sliced and batch.min_rating <= 1:
        bad = [t["turn"] for t in usf_dict["per_turn"] if t["rating"] <= 1]
        return _persist(
            artifacts_dir,
            report(
                verdict="rerun",
                stage=3,
                detail=f"user speech fidelity rating 1 on turn(s) {bad}",
                valid_end=valid_end_dict,
                behavioral_fidelity=bf_dict,
                speech_fidelity=usf_dict,
            ),
        )

    return _persist(
        artifacts_dir,
        report(
            verdict="score",
            stage=None,
            detail="all gates passed",
            valid_end=valid_end_dict,
            behavioral_fidelity=bf_dict,
            speech_fidelity=usf_dict,
        ),
    )
