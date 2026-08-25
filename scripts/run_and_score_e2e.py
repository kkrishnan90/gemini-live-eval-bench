#!/usr/bin/env python3
import json
import os
import sys
import time
from pathlib import Path
import httpx

API_BASE = "https://gemini-live-eval-api-1018963165306.us-central1.run.app"

ALLIED_CONTRACT = {
  "use_case": {
    "name": "Allied Insurance Policy & Claims Support (en-US)",
    "overview": "Provides a comprehensive English voice support contract for auto, home, and roadside insurance policyholders.",
    "resolution_definition": "Caller policy or claim issue is successfully resolved, verified, filed, or escalated.",
    "policies": [
      "Verify policyholder identity before disclosing coverage or modifying claims"
    ],
    "entity_types": [
      {"name": "policy_number", "pattern": "POL-\\d{6}", "spoken_style": "character-by-character"},
      {"name": "dob", "pattern": "\\d{4}-\\d{2}-\\d{2}", "spoken_style": "character-by-character"}
    ]
  },
  "agent_configs": [
    {
      "config_id": "allied-insurance-en-v1",
      "system_instruction": "You are the voice assistant for Allied Insurance Policy and Claims Support. Greet warmly, verify policyholder identity (policy number and DOB), check coverage, and conclude.",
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

    # 1. Clean slate
    step("1. Cleaning old scenarios")
    for env in client.get("/scenarios").json():
        sid = env["scenario"]["scenario_id"]
        client.delete(f"/scenarios/{sid}")
        print(f"Deleted old scenario: {sid}")

    # 2. Kickoff fresh generation
    step("2. Kicking off fresh scenario generation")
    resp = client.post("/scenarios/generate", json={
        "contract": ALLIED_CONTRACT,
        "n_single": 1,
        "n_multi": 0,
        "n_adversarial": 0
    })
    job_id = resp.json()["job_id"]
    print(f"Job kicked off: {job_id}")

    # 3. Wait for generation done
    start_t = time.time()
    while True:
        j = client.get(f"/scenarios/generate/{job_id}").json()
        st = j["status"]
        elapsed = int(time.time() - start_t)
        print(f"[{elapsed}s] Generation status: {st}")
        if st == "done":
            print(f"Generation done! Counts: {j.get('counts')}")
            break
        elif st == "failed":
            print(f"Generation failed: {j.get('error')}")
            sys.exit(1)
        time.sleep(5)

    # 4. Inspect & approve generated scenario
    step("4. Inspecting and approving fresh scenario")
    scenarios = client.get("/scenarios").json()
    approved_sid = None
    for env in scenarios:
        s = env["scenario"]
        sid = s["scenario_id"]
        print(f"Generated Scenario: {sid}")
        print("Decision tree nodes & variants:")
        for node in s["decision_tree"]:
            print(f"  Node {node['node_id']} ({node['evidence_kind']}):")
            for sp in node.get("required_agent_speech", []):
                for c in sp.get("required_concepts", []):
                    print(f"    Concept {c['concept_id']}: {[v['text'] for v in c['variants']]}")
        client.post(f"/scenarios/{sid}/review", json={"action": "approve", "reviewer": "web-ui"})
        print(f"Approved scenario: {sid}")
        approved_sid = sid

    # 5. Launch Run
    step("5. Launching run with noise-cafe-10db and bargein-natural-p20")
    run_id = f"e2e-bench-{int(time.time())}"
    run_payload = {
        "run_id": run_id,
        "agent_config_ids": ["allied-insurance-en-v1"],
        "scenario_set": [approved_sid],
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
            "purpose": "E2E benchmark execution scored for UI Results"
        }
    }

    resp = client.post("/runs?launch=true", json=run_payload)
    print("Run launched:", resp.status_code, resp.json())

    # 6. Monitor until scored
    step(f"6. Monitoring run {run_id} until completion & scoring")
    start_t = time.time()
    while True:
        r = client.get(f"/runs/{run_id}").json()
        states = r.get("states", {})
        trials = r.get("trials", 0)
        elapsed = int(time.time() - start_t)
        print(f"[{elapsed}s] States: {states}")
        scored = states.get("scored", 0)
        failed_infra = states.get("failed_infra", 0)
        if scored + failed_infra >= trials and trials > 0:
            print(f"All trials reached terminal state! Scored: {scored}, Failed infra: {failed_infra}")
            break
        time.sleep(5)

    # 7. Check Results API
    step(f"7. Fetching Results from /runs/{run_id}/results")
    results = client.get(f"/runs/{run_id}/results").json()
    print("Results response:")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
