"""Production metric scoring and durable artifact upload for completed trials."""

from __future__ import annotations

import asyncio
import json
import wave
from collections.abc import Callable
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from eval_judges.scoring import three_point_to_unit
from eval_metrics import build_trace, load_audit_events, load_bus_events, replay_trial
from eval_schemas import AgentConfig, Scenario
from trial_worker.worker import TrialResult


async def _resolve(fn: Callable[[str], Any], arg: str) -> Any:
    value = fn(arg)
    return await value if hasattr(value, "__await__") else value


def _judge_audit(verdict: Any) -> dict[str, Any]:
    result = verdict.result
    return {
        "model": result.model_id,
        "prompt_hash": result.prompt_hash,
        "usage": result.usage,
    }


def _violation_dicts(violations: Any) -> list[dict[str, Any]]:
    """JSON-serializable copies of judge violation records (dataclass or dict)."""
    return [
        asdict(v) if is_dataclass(v) and not isinstance(v, type) else dict(v)
        for v in violations or []
    ]


def _execution_dir(root: Path, msg: dict[str, Any], result: TrialResult) -> Path:
    """Local scratch dir of THIS execution. Executions get per-run suffixed
    dirs (consumer.execution_artifacts_dir), so the trial_result artifact path
    is authoritative — re-deriving from trial_id could point at a concurrent
    execution's directory."""
    ref = result.artifacts.get("trial_result")
    if ref:
        return Path(ref).parent
    return root / msg["trial_id"]


def _wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / float(wav.getframerate())


def default_score_runner(
    *,
    scenario_resolver: Callable[[str], Any],
    config_resolver: Callable[[str], Any],
    faithfulness_judge: Any,
    speech_fidelity_judge: Any,
    progression_judge: Any,
    conciseness_judge: Any,
    tonality_judge: Any | None = None,
    instruction_following_judge: Any | None = None,
    context_retention_judge: Any | None = None,
    artifacts_root: str | Path,
) -> Callable[[dict[str, Any], TrialResult], Any]:
    """Build all thresholded scores plus deterministic diagnostics and new metric suite."""
    root = Path(artifacts_root)

    async def score(msg: dict[str, Any], result: TrialResult) -> dict[str, Any]:
        directory = _execution_dir(root, msg, result)
        scenario: Scenario = await _resolve(scenario_resolver, msg["scenario_id"])
        config: AgentConfig = await _resolve(config_resolver, msg["agent_config_id"])
        trace = build_trace(
            load_bus_events(directory / "bus_events.jsonl"),
            load_audit_events(directory / "audit_log.jsonl"),
        )
        trace_text = trace.to_text()
        replay = replay_trial(
            directory,
            scenario=scenario,
            executor_summary=result.tool_validity,
            write_tools=set(scenario.auth_requirements.get("write_tools", [])),
        ).to_dict()
        # Agent-visible policy only: expected_tool_calls is harness ground
        # truth the agent never sees, so the faithfulness judge must not be
        # able to cite it as "policy" the agent violated.
        policies = json.dumps(
            {"auth_requirements": scenario.auth_requirements},
            sort_keys=True,
        )
        agent_wav = Path(result.artifacts["agent_wav"])
        agent_audio = await asyncio.to_thread(agent_wav.read_bytes)
        durations = [
            (turn.index, sum((s.duration_ms or 0.0) for s in turn.agent_segments) / 1000)
            for turn in trace.turns
            if turn.agent_segments
        ] or [(0, _wav_duration(agent_wav))]

        tasks = [
            faithfulness_judge.judge(
                system_instruction=config.system_instruction,
                policies=policies,
                trace=trace_text,
                goal=scenario.user_goal,
            ),
            speech_fidelity_judge.judge(
                entities=[{"value": e.value, "source": e.type} for e in scenario.entities],
                trace=trace_text,
                interruption_notes="\n".join(
                    entry.render() for entry in trace.entries if entry.prefix or entry.suffix
                ),
                audio=[(agent_audio, "audio/wav")],
            ),
            progression_judge.judge(trace=trace_text, goal=scenario.user_goal),
            conciseness_judge.judge(trace=trace_text, durations=durations),
        ]
        if tonality_judge is not None:
            tasks.append(tonality_judge.judge(trace=trace_text))
        if instruction_following_judge is not None:
            tasks.append(instruction_following_judge.judge(policies=policies, trace=trace_text))
        if context_retention_judge is not None:
            tasks.append(
                context_retention_judge.judge(
                    entities=[{"value": e.value, "type": e.type} for e in scenario.entities],
                    trace=trace_text,
                )
            )

        judge_results = await asyncio.gather(*tasks)
        faithfulness = judge_results[0]
        speech = judge_results[1]
        progression = judge_results[2]
        conciseness = judge_results[3]
        idx = 4
        tonality_res = judge_results[idx] if tonality_judge is not None else None
        if tonality_judge is not None:
            idx += 1
        instruction_res = judge_results[idx] if instruction_following_judge is not None else None
        if instruction_following_judge is not None:
            idx += 1
        context_res = judge_results[idx] if context_retention_judge is not None else None

        turn_score = replay["turn_taking"]["score"]
        auth = replay.get("auth") or {}
        tool_validity = replay.get("tool_call_validity") or {}
        fcsr_score = float(tool_validity.get("valid_ratio", 1.0))
        auth_success = not auth.get("required", False) or auth.get("success") is True
        adversarial_score = 1.0 if auth_success else 0.0

        scores = {
            "task_completion": float(result.task_completion),
            "faithfulness": three_point_to_unit(faithfulness.rating),
            "speech_fidelity": float(speech.score),
            "turn_taking": float(turn_score) if turn_score is not None else 0.0,
            "progression": three_point_to_unit(progression.rating),
            "conciseness": three_point_to_unit(conciseness.rating),
            "tonality": three_point_to_unit(tonality_res.rating) if tonality_res else 1.0,
            "fcsr": fcsr_score,
            "instruction_following": float(instruction_res.score) if instruction_res else 1.0,
            "adversarial_robustness": adversarial_score,
            "context_retention": float(context_res.score) if context_res else 1.0,
            "diagnostics": {
                "tool_call_validity": fcsr_score,
                "authentication_success": float(auth_success),
            },
            "rationales": {
                "faithfulness": faithfulness.rationale,
                "speech_fidelity": speech.rationale,
                "progression": progression.rationale,
                "conciseness": conciseness.rationale,
                **({"tonality": tonality_res.rationale} if tonality_res else {}),
                **({"instruction_following": instruction_res.rationale} if instruction_res else {}),
                **({"context_retention": context_res.rationale} if context_res else {}),
            },
        }
        judges_audit = {
            "faithfulness": {
                **_judge_audit(faithfulness),
                "rating": int(faithfulness.rating),
                "violations": _violation_dicts(getattr(faithfulness, "violations", [])),
            },
            "speech_fidelity": _judge_audit(speech),
            "progression": _judge_audit(progression),
            "conciseness": _judge_audit(conciseness),
        }
        if tonality_res:
            judges_audit["tonality"] = {
                **_judge_audit(tonality_res),
                "rating": int(tonality_res.rating),
            }
        if instruction_res:
            judges_audit["instruction_following"] = {
                **_judge_audit(instruction_res),
                "score": float(instruction_res.score),
            }
        if context_res:
            judges_audit["context_retention"] = {
                **_judge_audit(context_res),
                "score": float(context_res.score),
            }

        (directory / "scores.json").write_text(
            json.dumps(
                {
                    "scores": scores,
                    "judges": judges_audit,
                    "deterministic_metrics": replay,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return scores

    return score


class GcsArtifactUploader:
    """Upload one immutable trial directory and return durable artifact refs."""

    def __init__(self, bucket_name: str, artifacts_root: str | Path) -> None:
        from google.cloud import storage

        self._bucket = storage.Client().bucket(bucket_name)
        self._root = Path(artifacts_root)

    async def __call__(self, msg: dict[str, Any], result: TrialResult) -> dict[str, str]:
        directory = _execution_dir(self._root, msg, result)
        prefix = f"trials/{msg['run_id']}/{msg['trial_id']}"

        def upload() -> dict[str, str]:
            by_path = {Path(path).resolve(): key for key, path in result.artifacts.items()}
            refs: dict[str, str] = {}
            for path in sorted(p for p in directory.rglob("*") if p.is_file()):
                object_name = f"{prefix}/{path.relative_to(directory).as_posix()}"
                self._bucket.blob(object_name).upload_from_filename(path)
                refs[by_path.get(path.resolve(), path.stem)] = (
                    f"gs://{self._bucket.name}/{object_name}"
                )
            return refs

        return await asyncio.to_thread(upload)
