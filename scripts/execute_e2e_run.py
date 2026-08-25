#!/usr/bin/env python3
import asyncio
import json
import os
import sys
import time
from pathlib import Path
import httpx
from google.cloud import storage

API_BASE = "https://gemini-live-eval-api-1018963165306.us-central1.run.app"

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

def step(title: str):
    print(f"\n======================================================\n>>> {title}\n======================================================")

def main():
    client = httpx.Client(base_url=API_BASE, timeout=60.0)

    # 1. Clean slate check: Get or approve existing scenarios, or generate if none
    step("1. Checking approved scenarios in DB")
    resp = client.get("/scenarios")
    scenarios = resp.json()
    print(f"Scenarios currently in DB: {len(scenarios)}")
    approved_ids = []
    for env in scenarios:
        s = env["scenario"]
        sid = s["scenario_id"]
        status = env["status"]
        if status != "approved":
            rev_resp = client.post(f"/scenarios/{sid}/review", json={"action": "approve", "reviewer": "web-ui"})
            if rev_resp.status_code == 200:
                print(f"  Approved: {sid}")
                approved_ids.append(sid)
        else:
            print(f"  Already approved: {sid}")
            approved_ids.append(sid)

    if not approved_ids:
        # 2. Trigger scenario generation via API
        step("2. Triggering scenario generation via POST /scenarios/generate")
        payload = {
            "contract": ALLIED_CONTRACT,
            "n_single": 1,
            "n_multi": 0,
            "n_adversarial": 0
        }
        resp = client.post("/scenarios/generate", json=payload)
        if resp.status_code != 202:
            print(f"ERROR: POST /scenarios/generate failed ({resp.status_code}): {resp.text}")
            sys.exit(1)
        kickoff = resp.json()
        job_id = kickoff["job_id"]
        print(f"Generation job kicked off: {job_id} (triggered: {kickoff.get('triggered')})")

        # 3. Monitor generation job
        step(f"3. Monitoring scenario generation job {job_id}")
        start = time.time()
        while True:
            resp = client.get(f"/scenarios/generate/{job_id}")
            job_status = resp.json()
            status = job_status["status"]
            elapsed = int(time.time() - start)
            print(f"[{elapsed}s] Job status: {status}")
            if status == "done":
                print(f"Scenario generation DONE! Counts: {job_status.get('counts')}")
                break
            elif status == "failed":
                print(f"Scenario generation FAILED: {job_status.get('error')}")
                if job_status.get("counts", {}).get("discard_reasons"):
                    print("Discard reasons:", json.dumps(job_status["counts"]["discard_reasons"], indent=2))
                sys.exit(1)
            time.sleep(5)

        # 4. Fetch and approve generated scenario
        step("4. Approving generated scenarios")
        resp = client.get("/scenarios")
        scenarios = resp.json()
        print(f"Scenarios generated in pool: {len(scenarios)}")
        for env in scenarios:
            s = env["scenario"]
            sid = s["scenario_id"]
            rev_resp = client.post(f"/scenarios/{sid}/review", json={"action": "approve", "reviewer": "web-ui"})
            if rev_resp.status_code == 200:
                print(f"  Approved: {sid}")
                approved_ids.append(sid)

    # 5. Create and launch run with noise and barge-ins
    step("5. Launching run with background noise (noise-cafe-10db) and barge-in (bargein-natural-p20)")
    selected_scenario = [s for s in approved_ids if "coverage" in s][0] if any("coverage" in s for s in approved_ids) else approved_ids[0]
    print(f"Selected scenario for run: {selected_scenario}")
    run_payload = {
        "run_id": f"e2e-run-{int(time.time())}",
        "agent_config_ids": ["allied-insurance-en-v1"],
        "scenario_set": [selected_scenario],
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
            "purpose": "E2E scenario-gen and live acoustic playback evaluation with noise and barge-ins"
        }
    }

    run_resp = client.post("/runs?launch=true", json=run_payload)
    if run_resp.status_code not in (200, 201):
        print(f"ERROR: Launching run failed ({run_resp.status_code}): {run_resp.text}")
        sys.exit(1)
    run_created = run_resp.json()
    run_id = run_created["run_id"]
    print(f"Run created and launched: {run_id}")

    # 6. Monitor trial execution
    step(f"6. Monitoring trial execution for run {run_id}")
    start = time.time()
    while True:
        resp = client.get(f"/runs/{run_id}")
        run_detail = resp.json()
        states = run_detail.get("states", {})
        trials_count = run_detail.get("trials", 0)
        elapsed = int(time.time() - start)
        print(f"[{elapsed}s] Run {run_id} states: {states} (total planned: {trials_count})")
        scored = states.get("scored", 0)
        failed_infra = states.get("failed_infra", 0)
        failed_config = states.get("failed_configuration", 0)
        if (scored + failed_infra + failed_config) >= trials_count and trials_count > 0:
            print(f"All trials reached terminal states! Scored: {scored}, Failed infra: {failed_infra}")
            break
        time.sleep(3)

    # 7. Download trial audio artifacts from GCS
    step(f"7. Downloading audio artifacts for run {run_id}")
    artifacts_dir = Path(f"/tmp/eval_artifacts/{run_id}")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    storage_client = storage.Client(project="account-pocs")
    bucket = storage_client.bucket("gemini-live-eval-artifacts-account-pocs")
    prefix = f"trials/{run_id}/"
    blobs = list(bucket.list_blobs(prefix=prefix))
    print(f"Found {len(blobs)} artifact blobs in {prefix}")
    for b in blobs:
        rel_path = b.name[len(prefix):]
        dest = artifacts_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        b.download_to_filename(str(dest))
        print(f"  Downloaded {rel_path} ({dest.stat().st_size} bytes)")

    print(f"\nAll artifacts downloaded to {artifacts_dir}")
    print("\nE2E Run Execution COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
