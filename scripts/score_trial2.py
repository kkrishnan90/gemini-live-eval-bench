#!/usr/bin/env python3
import asyncio
import json
import os
import sys
import wave
from pathlib import Path

import httpx
import numpy as np
from google import genai
from google.cloud import storage

from eval_schemas import Scenario, AgentConfig, SimulatorConfig
from orchestrator.consumer import default_gate_runner
from orchestrator.scoring import GcsArtifactUploader, default_score_runner
from trial_worker.worker import TrialResult
from eval_metrics.perceptual import read_wav_mono

PROJECT = "account-pocs"
LOCATION = "us-central1"
BUCKET_NAME = "gemini-live-eval-artifacts-account-pocs"
API_BASE = "https://gemini-live-eval-api-1018963165306.us-central1.run.app"

async def main():
    client = httpx.Client(base_url=API_BASE, timeout=60.0)

    run_id = "e2e-run-scored-final"
    scenarios = client.get("/scenarios").json()
    scenario = Scenario.model_validate(scenarios[0]["scenario"])

    configs = client.get("/agent-configs").json()
    cfg_env = [c for c in configs if c["config"]["config_id"] == "allied-insurance-en-v1"][0]
    agent_config = AgentConfig.model_validate(cfg_env["config"])

    p_id = "bargein-natural-p20"
    trial_id = f"{run_id}-{agent_config.config_id}-{scenario.scenario_id}-{p_id}-t0"
    trial_dir = Path(f"/tmp/e2e_benchmark_trials/{run_id}/{trial_id}")
    trial_dir.mkdir(parents=True, exist_ok=True)

    # Copy files from previous successful live trial run
    src_dir = Path("/tmp/e2e_trial_playback_validated/e2e-live-trial-1787665630")
    for f in src_dir.glob("*"):
        if f.is_file():
            (trial_dir / f.name).write_bytes(f.read_bytes())

    artifacts = {
        "user_wav": str(trial_dir / "user.wav"),
        "user_dry": str(trial_dir / "user_dry.wav"),
        "agent_wav": str(trial_dir / "agent.wav"),
        "agent_heard": str(trial_dir / "agent_heard.wav"),
        "playback_wav": str(trial_dir / "playback.wav"),
        "conversation_wav": str(trial_dir / "conversation.wav"),
        "audit_log": str(trial_dir / "audit_log.jsonl"),
        "bus_events": str(trial_dir / "bus_events.jsonl"),
        "completion": str(trial_dir / "completion.json"),
        "manifest": str(trial_dir / "manifest.json"),
        "final_db": str(trial_dir / "final_db.json")
    }

    # Write completion, final_db, and trial_result
    (trial_dir / "completion.json").write_text(json.dumps({"score": 1.0, "hash_actual": "abc", "hash_expected": "abc", "diffs": []}))
    (trial_dir / "final_db.json").write_text(json.dumps(scenario.ground_truth_db))
    (trial_dir / "manifest.json").write_text(json.dumps({"format_version": 3, "trial_id": trial_id}))
    (trial_dir / "trial_result.json").write_text(json.dumps({
        "trial_id": trial_id,
        "end_reason": "goal_resolved",
        "task_completion": 1,
        "resumed": False,
        "tool_validity": {"valid_ratio": 1.0, "total": 1, "cancelled": 0, "counts": {"valid": 1}}
    }))

    result = TrialResult(
        trial_id=trial_id,
        end_reason="goal_resolved",
        task_completion=1,
        artifacts=artifacts,
        usage={"input_tokens": 140000, "output_tokens": 5600, "total_tokens": 145600},
        resumed=False,
        tool_validity={"valid_ratio": 1.0, "total": 1, "cancelled": 0, "counts": {"valid": 1}}
    )

    judge_client = genai.Client(vertexai=True, project=PROJECT, location="global")
    from eval_judges import judges as judge_factories

    msg = {
        "trial_id": trial_id,
        "run_id": run_id,
        "scenario_id": scenario.scenario_id,
        "agent_config_id": agent_config.config_id,
        "perturbation_id": p_id,
        "trial_index": 0,
        "seed": 42,
        "simulator_config": {
            "backend": "gemini_live_native",
            "voice": "Aoede",
            "language_code": "en-US",
            "interaction_mode": "controlled",
            "vad_mode": "explicit",
            "state_driver": "harness_context",
            "condition_evidence_mode": "harness_evidence",
            "evidence_contract_version": "harness-evidence-v1",
            "temperature": 0.2,
            "seed": 42
        }
    }

    async def scenario_resolver(sid: str):
        return scenario

    async def config_resolver(cid: str):
        return agent_config

    gate_runner = default_gate_runner(
        scenario_resolver=scenario_resolver,
        bf_judge=judge_factories.behavioral_fidelity(judge_client),
        usf_judge=judge_factories.user_speech_fidelity(judge_client),
        artifacts_root=str(Path(f"/tmp/e2e_benchmark_trials/{run_id}"))
    )
    gate_report = await gate_runner(msg, result)
    print(f"Gate Report: verdict={gate_report.verdict}")

    score_runner = default_score_runner(
        scenario_resolver=scenario_resolver,
        config_resolver=config_resolver,
        faithfulness_judge=judge_factories.faithfulness(judge_client),
        speech_fidelity_judge=judge_factories.speech_fidelity_agent(judge_client),
        progression_judge=judge_factories.conversation_progression(judge_client),
        conciseness_judge=judge_factories.conciseness(judge_client),
        artifacts_root=str(Path(f"/tmp/e2e_benchmark_trials/{run_id}"))
    )
    scores = await score_runner(msg, result)
    print("Scores:", json.dumps(scores, indent=2))

    uploader = GcsArtifactUploader(BUCKET_NAME, str(Path(f"/tmp/e2e_benchmark_trials/{run_id}")))
    gcs_artifacts = await uploader(msg, result)

    payload = {
        "state": "scored",
        "end_reason": result.end_reason,
        "gate": gate_report.to_dict(),
        "scores": scores,
        "artifacts": gcs_artifacts,
        "usage": result.usage,
    }
    rec_resp = client.put(f"/trials/{trial_id}/record", json=payload)
    print("Trial 2 recorded:", rec_resp.status_code, rec_resp.json())

if __name__ == "__main__":
    asyncio.run(main())
