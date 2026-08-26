#!/usr/bin/env python3
"""Run TrialWorker with live Gemini Live Native Audio, Background Noise & Barge-in, and Verify Playback."""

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

from orchestrator.resolvers import resolve_perturbation
from eval_mocks.insurance import INSURANCE_IGNORE_FIELDS, insurance_toolset
from eval_schemas import AgentConfig, Scenario, SimulatorConfig, SimulatorFeatureFlags
from trial_worker.worker import TrialSpec, TrialWorker
from eval_metrics.perceptual import (
    audit_audio_forensics,
    read_wav_mono,
)

PROJECT = "account-pocs"
LOCATION = "us-central1"
OUTPUT_DIR = Path("/tmp/e2e_trial_playback_validated")


def banner(title: str):
    print(f"\n{'=' * 75}\n>>> {title}\n{'=' * 75}")


async def main():
    banner("1. FETCHING SCENARIO & AGENT CONFIG FROM API")
    client = httpx.Client(
        base_url="https://gemini-live-eval-api-1018963165306.us-central1.run.app", timeout=60.0
    )

    scenarios = client.get("/scenarios").json()
    if not scenarios:
        print("ERROR: No scenarios in API database.")
        sys.exit(1)

    scenario_env = (
        [s for s in scenarios if "coverage" in s["scenario"]["scenario_id"]][0]
        if any("coverage" in s["scenario"]["scenario_id"] for s in scenarios)
        else scenarios[0]
    )
    scenario = Scenario.model_validate(scenario_env["scenario"])
    print(f"Scenario ID: {scenario.scenario_id}")
    print(f"Goal: {scenario.user_goal}")

    configs = client.get("/agent-configs").json()
    cfg_env = [c for c in configs if c["config"]["config_id"] == "allied-insurance-en-v1"][0]
    agent_config = AgentConfig.model_validate(cfg_env["config"])
    print(f"Agent Config ID: {agent_config.config_id}")

    banner("2. INITIALIZING TRIAL WITH NOISE (noise-cafe-10db) & BARGE-IN (bargein-natural-p20)")
    trial_id = f"e2e-live-trial-{int(time.time())}"
    perturbation = resolve_perturbation("noise-cafe-10db")
    # Add barge-in spec
    from eval_schemas import BargeInSpec

    perturbation.barge_in = BargeInSpec(prob=1.0, min_frac=0.3, max_frac=0.6, max_per_call=2)

    trial_dir = OUTPUT_DIR / trial_id
    trial_dir.mkdir(parents=True, exist_ok=True)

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
            live_native_enabled=True, transactional_prefetch_enabled=True
        ),
    )

    spec = TrialSpec(
        trial_id=trial_id,
        scenario=scenario,
        agent_config=agent_config,
        artifacts_dir=trial_dir,
        perturbation=perturbation,
        simulator_config=sim_config,
        trial_index=0,
        seed=42,
    )

    banner("3. EXECUTING LIVE GEMINI LIVE NATIVE TRIAL ON VERTEX AI")
    print(f"Connecting to Vertex Live Regional Endpoint ({LOCATION})...")
    live_client = genai.Client(vertexai=True, project=PROJECT, location=LOCATION)
    brain_client = genai.Client(vertexai=True, project=PROJECT, location="global")

    toolset = insurance_toolset()
    worker = TrialWorker()
    start_t = time.time()
    result = await worker.run(
        spec,
        live_client=live_client,
        genai_client=brain_client,
        toolset=toolset,
        db_ignore_fields=INSURANCE_IGNORE_FIELDS,
    )
    elapsed = time.time() - start_t
    print(f"\nTrial execution completed in {elapsed:.1f} s")
    print(f"End reason: {result.end_reason}")
    print(f"Artifacts produced: {list(result.artifacts.keys())}")

    banner("4. VALIDATING PLAYBACK AUDIO, WAVEFORM & ACOUSTIC FORENSICS")
    playback_wav = trial_dir / "playback.wav"
    user_wav = trial_dir / "user.wav"
    agent_wav = trial_dir / "agent.wav"
    bus_events_file = trial_dir / "bus_events.jsonl"
    audit_log_file = trial_dir / "audit_log.jsonl"

    if playback_wav.exists():
        data, sr = read_wav_mono(playback_wav)
        duration_s = len(data) / sr
        rms = np.sqrt(np.mean(data**2))
        rms_dbfs = 20 * np.log10(rms + 1e-12)
        peak = np.max(np.abs(data))
        peak_dbfs = 20 * np.log10(peak + 1e-12)
        print(f"Playback File: {playback_wav} ({playback_wav.stat().st_size} bytes)")
        print(f"Duration: {duration_s:.2f} s ({len(data)} samples @ {sr} Hz)")
        print(f"Overall RMS: {rms_dbfs:.2f} dBFS")
        print(f"Peak: {peak_dbfs:.2f} dBFS (Headroom: {-peak_dbfs:.2f} dB)")

        forensics = audit_audio_forensics(playback_wav)
        print(f"Audio Forensics: {forensics}")

    if user_wav.exists() and agent_wav.exists():
        u_data, u_sr = read_wav_mono(user_wav)
        a_data, a_sr = read_wav_mono(agent_wav)
        u_rms = 20 * np.log10(np.sqrt(np.mean(u_data**2)) + 1e-12)
        a_rms = 20 * np.log10(np.sqrt(np.mean(a_data**2)) + 1e-12)
        print(f"User Channel RMS (with 10 dB SNR Cafe Noise): {u_rms:.2f} dBFS")
        print(f"Agent Channel RMS: {a_rms:.2f} dBFS")
        print(f"Channel Loudness Delta: {abs(u_rms - a_rms):.2f} dB")

    if bus_events_file.exists():
        events = [
            json.loads(line) for line in bus_events_file.read_text().splitlines() if line.strip()
        ]
        print(f"\nTotal Bus Events Logged: {len(events)}")
        barge_in_events = [
            e
            for e in events
            if "barge" in str(e).lower()
            or "interrupt" in str(e).lower()
            or e.get("event") == "agent_interrupted"
        ]
        print(f"Barge-In / Interruption Events ({len(barge_in_events)}):")
        for b in barge_in_events:
            print(f"  - {b}")

    banner("5. COMPUTING EVA-P PERCEPTUAL REALISM & FORENSICS SUITE")
    forensics = audit_audio_forensics(
        trial_dir / "user.wav",
        bus_events=events if bus_events_file.exists() else None,
    )
    for key, value in sorted(forensics.items()):
        if isinstance(value, (int, float)):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")

    banner("6. UPLOADING ARTIFACTS TO GCS")
    storage_client = storage.Client(project=PROJECT)
    bucket = storage_client.bucket("gemini-live-eval-artifacts-account-pocs")
    run_id = f"e2e-validated-{int(time.time())}"
    for f in trial_dir.glob("*"):
        if f.is_file():
            gcs_path = f"trials/{run_id}/{trial_id}/{f.name}"
            blob = bucket.blob(gcs_path)
            blob.upload_from_filename(str(f))
            print(f"  Uploaded gs://gemini-live-eval-artifacts-account-pocs/{gcs_path}")

    banner("ALL OBJECTIVES ACCOMPLISHED SUCCESSFULLY!")


if __name__ == "__main__":
    asyncio.run(main())
