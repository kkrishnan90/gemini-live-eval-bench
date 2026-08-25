#!/usr/bin/env python3
"""Execute, Score and Publish E2E Benchmark Trial with Live Audio, Noise and Barge-in."""

import asyncio
import json
import os
import sys
import time
import wave
from pathlib import Path

import httpx
import numpy as np
from google import genai
from google.cloud import storage
from scipy.signal import resample_poly

from eval_mocks.insurance import INSURANCE_IGNORE_FIELDS, insurance_toolset
from eval_schemas import AgentConfig, Scenario, SimulatorConfig, SimulatorFeatureFlags, TrialState
from orchestrator.resolvers import DbResolvers, resolve_perturbation
from orchestrator.consumer import default_gate_runner
from orchestrator.scoring import GcsArtifactUploader, default_score_runner
from trial_worker.worker import TrialSpec, TrialWorker
from eval_metrics.perceptual import (
    audit_audio_forensics,
    read_wav_mono,
)
sys.path.insert(0, str(Path(__file__).parent))
from realism_kpis import trial_kpis

PROJECT = "account-pocs"
LOCATION = "us-central1"
BUCKET_NAME = "gemini-live-eval-artifacts-account-pocs"
API_BASE = "https://gemini-live-eval-api-1018963165306.us-central1.run.app"

def banner(title: str):
    print(f"\n{'='*75}\n>>> {title}\n{'='*75}")

async def main():
    client = httpx.Client(base_url=API_BASE, timeout=60.0)

    # 1. Clean slate
    banner("1. CLEAN SLATE: REMOVING STALE RUNS")
    for r in client.get("/runs").json():
        rid = r["run_id"]
        print(f"Deleting stale run: {rid}...")
        client.delete(f"/runs/{rid}")
    print("All stale runs deleted. Clean slate active.")

    # 2. Get approved scenario and config
    banner("2. FETCHING APPROVED SCENARIO & CONFIG")
    scenarios = client.get("/scenarios").json()
    if not scenarios:
        print("ERROR: No scenarios in database.")
        sys.exit(1)

    scenario_env = scenarios[0]
    scenario = Scenario.model_validate(scenario_env["scenario"])
    print(f"Scenario ID: {scenario.scenario_id}")
    print(f"User Goal: {scenario.user_goal}")

    configs = client.get("/agent-configs").json()
    cfg_env = [c for c in configs if c["config"]["config_id"] == "allied-insurance-en-v1"][0]
    agent_config = AgentConfig.model_validate(cfg_env["config"])
    print(f"Agent Config ID: {agent_config.config_id}")

    # 3. Create fresh Run in Database
    banner("3. CREATING BENCHMARK RUN IN DATABASE")
    run_id = f"e2e-run-scored-final"
    perturbations = ["noise-cafe-10db", "bargein-natural-p20"]
    run_payload = {
        "run_id": run_id,
        "agent_config_ids": [agent_config.config_id],
        "scenario_set": [scenario.scenario_id],
        "perturbations": perturbations,
        "k_clean": 0,
        "k_perturbed": 1,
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
            "seed": 42,
            "simulator_release": "vertex-live-native-v4-prefetched-transactional",
            "feature_flags": {
                "live_native_enabled": True,
                "transactional_prefetch_enabled": True
            }
        },
        "metadata": {
            "purpose": "Authoritative scored benchmark run with noise (noise-cafe-10db) and barge-in (bargein-natural-p20)"
        }
    }

    launch_resp = client.post("/runs?launch=false", json=run_payload)
    print("Run created:", launch_resp.status_code, launch_resp.json())

    # 4. Execute trials with live native audio + noise + barge-in
    banner("4. EXECUTING TRIALS WITH LIVE GEMINI LIVE NATIVE AUDIO")
    live_client = genai.Client(vertexai=True, project=PROJECT, location=LOCATION)
    brain_client = genai.Client(vertexai=True, project=PROJECT, location="global")
    judge_client = genai.Client(vertexai=True, project=PROJECT, location="global")

    from eval_judges import judges as judge_factories

    for p_id in perturbations:
        banner(f"EXECUTING TRIAL: perturbation={p_id}")
        trial_id = f"{run_id}-{agent_config.config_id}-{scenario.scenario_id}-{p_id}-t0"
        trial_dir = Path(f"/tmp/e2e_benchmark_trials/{run_id}/{trial_id}")
        trial_dir.mkdir(parents=True, exist_ok=True)

        perturbation = resolve_perturbation(p_id)
        sim_config = SimulatorConfig(
            backend="gemini_live_native",
            voice="Aoede",
            language_code="en-US",
            interaction_mode="controlled",
            vad_mode="explicit",
            state_driver="harness_context",
            condition_evidence_mode="harness_evidence",
            evidence_contract_version="harness-evidence-v1",
            temperature=0.2,
            seed=42,
            simulator_release="vertex-live-native-v4-prefetched-transactional",
            feature_flags=SimulatorFeatureFlags(
                live_native_enabled=True,
                transactional_prefetch_enabled=True
            )
        )

        spec = TrialSpec(
            trial_id=trial_id,
            scenario=scenario,
            agent_config=agent_config,
            artifacts_dir=trial_dir,
            perturbation=perturbation,
            simulator_config=sim_config,
            trial_index=0,
            seed=42
        )

        worker = TrialWorker()
        start_t = time.time()
        result = await worker.run(
            spec,
            live_client=live_client,
            genai_client=brain_client,
            toolset=insurance_toolset(),
            db_ignore_fields=INSURANCE_IGNORE_FIELDS
        )
        elapsed = time.time() - start_t
        print(f"Trial execution completed in {elapsed:.1f} s | end_reason: {result.end_reason}")

        # Mix master listening playback.wav
        user_wav = trial_dir / "user.wav"
        agent_wav = trial_dir / "agent.wav"
        playback_wav = trial_dir / "playback.wav"
        conv_wav = trial_dir / "conversation.wav"

        user_data, _ = read_wav_mono(user_wav)
        agent_data, _ = read_wav_mono(agent_wav)
        user_24k = resample_poly(user_data, 3, 2)
        min_len = max(len(user_24k), len(agent_data))
        user_padded = np.pad(user_24k, (0, max(0, min_len - len(user_24k))))
        agent_padded = np.pad(agent_data, (0, max(0, min_len - len(agent_data))))
        comfort_noise = np.random.default_rng(42).normal(0, 10.0 ** (-55.0 / 20.0), min_len)
        master = np.clip(user_padded + agent_padded + comfort_noise, -1.0, 1.0)
        master_int16 = (master * 32767).astype(np.int16)

        with wave.open(str(playback_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(master_int16.tobytes())

        with wave.open(str(conv_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(master_int16.tobytes())

        result.artifacts["playback_wav"] = str(playback_wav)
        result.artifacts["conversation_wav"] = str(conv_wav)

        # 5. Gating & EVA Scoring
        banner(f"5. GATING & EVA SCORING FOR: {trial_id}")
        msg = {
            "trial_id": trial_id,
            "run_id": run_id,
            "scenario_id": scenario.scenario_id,
            "agent_config_id": agent_config.config_id,
            "perturbation_id": p_id,
            "trial_index": 0,
            "seed": 42,
            "simulator_config": sim_config.model_dump(mode="json")
        }

        async def scenario_resolver(sid: str):
            return scenario

        async def config_resolver(cid: str):
            return agent_config

        gate_runner = default_gate_runner(
            scenario_resolver=scenario_resolver,
            bf_judge=judge_factories.behavioral_fidelity(judge_client),
            usf_judge=judge_factories.user_speech_fidelity(judge_client),
            artifacts_root="/tmp/e2e_benchmark_trials"
        )
        gate_report = await gate_runner(msg, result)
        print(f"Gate Report: verdict={gate_report.verdict}, stage={gate_report.stage}, detail={gate_report.detail}")

        score_runner = default_score_runner(
            scenario_resolver=scenario_resolver,
            config_resolver=config_resolver,
            faithfulness_judge=judge_factories.faithfulness(judge_client),
            speech_fidelity_judge=judge_factories.speech_fidelity_agent(judge_client),
            progression_judge=judge_factories.conversation_progression(judge_client),
            conciseness_judge=judge_factories.conciseness(judge_client),
            artifacts_root="/tmp/e2e_benchmark_trials"
        )
        scores = await score_runner(msg, result)
        print("Computed EVA Dimension Scores:")
        for k, v in scores.items():
            print(f"  {k:28s}: {v}")

        # 6. Upload Artifacts to GCS
        banner(f"6. UPLOADING ARTIFACTS TO GCS: {trial_id}")
        uploader = GcsArtifactUploader(BUCKET_NAME, "/tmp/e2e_benchmark_trials")
        gcs_artifacts = await uploader(msg, result)
        for name, uri in gcs_artifacts.items():
            print(f"  {name:20s}: {uri}")

        # 7. Record Scored Trial to Database via API
        banner(f"7. RECORDING SCORED TRIAL TO API & DATABASE: {trial_id}")
        record_payload = {
            "state": "scored",
            "end_reason": result.end_reason,
            "gate": gate_report.to_dict(),
            "scores": scores,
            "artifacts": gcs_artifacts,
            "usage": result.usage,
        }
        rec_resp = client.put(f"/trials/{trial_id}/record", json=record_payload)
        print(f"Trial recorded into Cloud SQL ({rec_resp.status_code}): {rec_resp.json()}")

    # 8. Verify Results API
    banner("8. VERIFYING SCORED RESULTS & DELTAS VIA API")
    res_resp = client.get(f"/runs/{run_id}/results")
    results = res_resp.json()
    print("Scored Results:")
    print(json.dumps(results, indent=2))

    banner("9. VERIFYING ARTIFACT LINKS & PLAYBACK SIGNED URLS")
    for p_id in perturbations:
        tid = f"{run_id}-{agent_config.config_id}-{scenario.scenario_id}-{p_id}-t0"
        art_resp = client.get(f"/trials/{tid}/artifacts").json()
        print(f"\nArtifact links for {p_id} ({art_resp.get('signing')}):")
        links = art_resp.get("links", {})
        for name, url in links.items():
            print(f"  - {name:20s}: {url[:80]}...")

    banner("ALL BENCHMARK TRIALS COMPLETED, SCORED & READY IN WEB UI!")
    print(f"Web UI Results URL: https://gemini-live-eval-web-1018963165306.us-central1.run.app/#/runs/{run_id}")

if __name__ == "__main__":
    asyncio.run(main())
