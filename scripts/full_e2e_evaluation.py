#!/usr/bin/env python3
"""End-to-End Benchmark Execution, Audio Playback Validation & Nuance Audit."""

import json
import os
import sys
import time
import wave
from pathlib import Path

import httpx
import numpy as np
from google.cloud import storage

from eval_metrics.perceptual import (
    audit_audio_forensics,
    evaluate_perceptual_realism,
    read_wav_mono,
)

API_BASE = "https://gemini-live-eval-api-1018963165306.us-central1.run.app"
ARTIFACTS_DIR = Path("/tmp/e2e_playback_artifacts")

ALLIED_CONTRACT = {
  "use_case": {
    "name": "Allied Insurance Policy & Claims Support (en-US)",
    "overview": "Provides a comprehensive English voice support contract for auto, home, and roadside insurance policyholders.",
    "resolution_definition": "Caller policy or claim issue is successfully resolved, verified, filed, or escalated.",
    "policies": [
      "Verify policyholder identity before disclosing coverage or modifying claims",
      "Never invent coverage amounts or deductible terms without tool data"
    ],
    "entity_types": [
      {"name": "policy_number", "pattern": "POL-\\d{6}", "spoken_style": "character-by-character"},
      {"name": "dob", "pattern": "\\d{4}-\\d{2}-\\d{2}", "spoken_style": "character-by-character"}
    ]
  },
  "agent_configs": [
    {
      "config_id": "allied-insurance-en-v1",
      "system_instruction": "You are the voice assistant for Allied Insurance Policy and Claims Support. Greet the caller warmly, verify policyholder identity (collect policy number and DOB and call verify_policyholder), then check coverage details.",
      "voice": "Aoede",
      "language": "en-US",
      "model": "gemini-live-2.5-flash-native-audio",
      "vad": {
        "start_sensitivity": "LOW",
        "end_sensitivity": "LOW",
        "prefix_padding_ms": None,
        "silence_duration_ms": None
      },
      "affective": False,
      "proactivity": False,
      "temperature": None,
      "seed": None,
      "tools": [
        {
          "name": "verify_policyholder",
          "description": "Verify policyholder identity before disclosing coverage or modifying claims. Requires policy number and date of birth.",
          "parameters": {
            "type": "object",
            "properties": {
              "policy_number": {"type": "string", "pattern": "POL-\\d{6}", "description": "Policy number, e.g. POL-849201."},
              "dob": {"type": "string", "pattern": "\\d{4}-\\d{2}-\\d{2}", "description": "Date of birth in YYYY-MM-DD format, e.g. 1988-05-14."}
            },
            "required": ["policy_number", "dob"]
          }
        },
        {
          "name": "get_policy_coverage",
          "description": "Fetch active coverage details, deductibles, and policy status for a verified policyholder.",
          "parameters": {
            "type": "object",
            "properties": {
              "policy_number": {"type": "string", "pattern": "POL-\\d{6}", "description": "Verified policy number."},
              "coverage_type": {"type": "string", "enum": ["collision", "comprehensive", "roadside", "liability", "all"], "description": "Type of coverage to query."}
            },
            "required": ["policy_number"]
          }
        }
      ]
    }
  ]
}

def banner(msg: str):
    print(f"\n{'='*70}\n>>> {msg}\n{'='*70}")

def run_e2e():
    client = httpx.Client(base_url=API_BASE, timeout=60.0)

    # 1. Clean Slate: Get existing scenarios
    banner("1. CLEAN SLATE: Scenarios & Data Management")
    existing_scenarios = client.get("/scenarios").json()
    print(f"Current scenarios in database: {len(existing_scenarios)}")
    for env in existing_scenarios:
        sid = env["scenario"]["scenario_id"]
        status = env["status"]
        print(f"  - {sid} (status: {status})")

    # 2. Check if approved scenario ready or kick off generation
    approved_scenarios = [env["scenario"]["scenario_id"] for env in existing_scenarios if env["status"] == "approved"]
    if not approved_scenarios:
        banner("2. KICKING OFF SCENARIO GENERATION (POST /scenarios/generate)")
        payload = {
            "contract": ALLIED_CONTRACT,
            "n_single": 1,
            "n_multi": 0,
            "n_adversarial": 0
        }
        kickoff_resp = client.post("/scenarios/generate", json=payload)
        if kickoff_resp.status_code != 202:
            print(f"Failed to trigger scenario generation: {kickoff_resp.status_code} {kickoff_resp.text}")
            sys.exit(1)
        job_id = kickoff_resp.json()["job_id"]
        print(f"Scenario generation triggered with job_id: {job_id}")

        start_t = time.time()
        while True:
            job_status = client.get(f"/scenarios/generate/{job_id}").json()
            st = job_status["status"]
            elapsed = int(time.time() - start_t)
            print(f"[{elapsed}s] Scenario generation status: {st}")
            if st == "done":
                print(f"Scenario generation completed! Counts: {job_status.get('counts')}")
                break
            elif st == "failed":
                print(f"Scenario generation failed: {job_status.get('error')}")
                sys.exit(1)
            time.sleep(5)

        # Approve generated scenarios
        banner("3. APPROVING GENERATED SCENARIOS")
        fresh_scenarios = client.get("/scenarios").json()
        for env in fresh_scenarios:
            sid = env["scenario"]["scenario_id"]
            rev = client.post(f"/scenarios/{sid}/review", json={"action": "approve", "reviewer": "web-ui"})
            print(f"  Approved {sid}: {rev.status_code}")
            approved_scenarios.append(sid)
    else:
        print(f"Using approved scenario from pool: {approved_scenarios[0]}")

    target_scenario = approved_scenarios[0]

    # 4. Launch Run with Noise (noise-cafe-10db) and Barge-In (bargein-natural-p20)
    banner(f"4. LAUNCHING EVALUATION RUN with Noise & Barge-in")
    run_id = f"e2e-live-run-{int(time.time())}"
    run_payload = {
        "run_id": run_id,
        "agent_config_ids": ["allied-insurance-en-v1"],
        "scenario_set": [target_scenario],
        "perturbations": ["noise-cafe-10db", "bargein-natural-p20"],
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
            "purpose": "E2E acoustic & conversational benchmark run with noise and barge-ins"
        }
    }

    launch_resp = client.post("/runs?launch=true", json=run_payload)
    if launch_resp.status_code not in (200, 201):
        print(f"Run launch failed ({launch_resp.status_code}): {launch_resp.text}")
        sys.exit(1)
    print(f"Run launched successfully: {run_id}")
    print(f"Estimated trials: {launch_resp.json().get('trials_planned')}")

    # 5. Monitor Run until completion
    banner(f"5. MONITORING TRIAL EXECUTION for run: {run_id}")
    start_t = time.time()
    while True:
        r_resp = client.get(f"/runs/{run_id}").json()
        states = r_resp.get("states", {})
        trials_count = r_resp.get("trials", 0)
        elapsed = int(time.time() - start_t)
        print(f"[{elapsed}s] States: {states} (planned: {trials_count})")
        scored = states.get("scored", 0)
        failed_infra = states.get("failed_infra", 0)
        failed_config = states.get("failed_configuration", 0)
        if (scored + failed_infra + failed_config) >= trials_count and trials_count > 0:
            print(f"Run reached terminal settlement! (scored={scored}, failed_infra={failed_infra})")
            break
        time.sleep(5)

    # 6. Download Artifacts from GCS
    banner(f"6. DOWNLOADING AUDIO ARTIFACTS FROM GCS")
    run_dir = ARTIFACTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    storage_client = storage.Client(project="account-pocs")
    bucket = storage_client.bucket("gemini-live-eval-artifacts-account-pocs")
    prefix = f"trials/{run_id}/"
    blobs = list(bucket.list_blobs(prefix=prefix))
    print(f"Found {len(blobs)} artifact blobs for {run_id}")
    for b in blobs:
        rel = b.name[len(prefix):]
        dest = run_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        b.download_to_filename(str(dest))
        print(f"  Downloaded: {rel} ({dest.stat().st_size} bytes)")

    # 7. Acoustic & Perceptual Playback Forensics
    banner("7. ACOUSTIC FORENSICS & PERCEPTUAL REALISM VALIDATION")
    trial_dirs = [d for d in run_dir.glob("*") if d.is_dir()]
    for tdir in trial_dirs:
        trial_name = tdir.name
        print(f"\n========================================================")
        print(f" AUDITING TRIAL: {trial_name}")
        print(f"========================================================")

        playback_wav = tdir / "playback.wav"
        user_wav = tdir / "user.wav"
        agent_wav = tdir / "agent.wav"
        bus_events_file = tdir / "bus_events.jsonl"
        metrics_file = tdir / "metrics.json"

        if metrics_file.exists():
            print("\n--- SCORED METRICS ---")
            metrics = json.loads(metrics_file.read_text())
            print(json.dumps(metrics, indent=2))

        if bus_events_file.exists():
            print("\n--- BUS EVENTS & TURN-TAKING ---")
            events = [json.loads(line) for line in bus_events_file.read_text().splitlines() if line.strip()]
            print(f"Total bus events: {len(events)}")
            for e in events:
                etype = e.get("event") or e.get("type")
                ts = e.get("ts_ms") or e.get("timestamp_ms") or e.get("t_ms", 0)
                detail = {k: v for k, v in e.items() if k not in ("event", "type", "ts_ms", "timestamp_ms", "t_ms")}
                print(f"  [{ts:8.1f} ms] {etype:25s} {detail}")

        if playback_wav.exists():
            print("\n--- PLAYBACK AUDIO ANALYSIS ---")
            data, sr = read_wav_mono(playback_wav)
            duration_s = len(data) / sr
            rms = np.sqrt(np.mean(data**2))
            rms_dbfs = 20 * np.log10(rms + 1e-12)
            peak = np.max(np.abs(data))
            peak_dbfs = 20 * np.log10(peak + 1e-12)
            print(f"Duration: {duration_s:.2f} s ({len(data)} samples @ {sr} Hz)")
            print(f"Overall RMS: {rms_dbfs:.2f} dBFS (includes -55 dBFS comfort noise floor)")
            print(f"Peak: {peak_dbfs:.2f} dBFS (headroom: {-peak_dbfs:.2f} dB)")

            forensics = audit_audio_forensics(playback_wav)
            print(f"Audio Forensics: {forensics}")

            eva_p = evaluate_perceptual_realism(tdir)
            print("\n--- EVA-P PERCEPTUAL REALISM SUITE ---")
            print(f"Composite EVA-P Score: {eva_p.composite_score:.4f}")
            print(f"  - PEI (Prosodic Entrainment Index):       {eva_p.pei:.4f}")
            print(f"  - BAP (Biological Acoustic Presence):     {eva_p.bap:.4f}")
            print(f"  - MTNS (Micro-Timing Naturalness Score):  {eva_p.mtns:.4f}")
            print(f"  - VAI (Vocoder Artifact Index):           {eva_p.vai:.4f}")

    banner("E2E BENCHMARK EXECUTION & AUDIO VALIDATION COMPLETE!")

if __name__ == "__main__":
    run_e2e()
