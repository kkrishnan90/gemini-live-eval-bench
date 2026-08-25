# Live Eval Bench — Deployment Status

---

## Authoritative Deployment Record

- **GCP Project:** `account-pocs`
- **Region:** `us-central1`
- **Current Git Commit:** [`56c45c1`](https://github.com/kkrishnan90/gemini-live-eval-bench/commit/56c45c1)
- **Deployed Image Tag:** `sha-56c45c1`
- **Deployment Date:** 2026-08-25
- **Status:** **ACTIVE & SERVING 100% TRAFFIC**

---

## Active Service Endpoints

1. **API Service:**
   - **Service Name:** `gemini-live-eval-api`
   - **Revision:** `gemini-live-eval-api-00077-m9g`
   - **Image:** `us-central1-docker.pkg.dev/account-pocs/gemini-live-eval-images/api:sha-56c45c1`
   - **Endpoint URL:** `https://gemini-live-eval-api-1018963165306.us-central1.run.app`
   - **Health Check:** `https://gemini-live-eval-api-1018963165306.us-central1.run.app/health` (`{"status":"ok"}`)

2. **Orchestrator Service:**
   - **Service Name:** `gemini-live-eval-orchestrator`
   - **Revision:** `gemini-live-eval-orchestrator-00124-ktm`
   - **Image:** `us-central1-docker.pkg.dev/account-pocs/gemini-live-eval-images/orchestrator:sha-56c45c1`
   - **Endpoint URL:** `https://gemini-live-eval-orchestrator-1018963165306.us-central1.run.app`

3. **Scenario Generation Job:**
   - **Job Name:** `gemini-live-eval-scenario-gen`
   - **Image:** `us-central1-docker.pkg.dev/account-pocs/gemini-live-eval-images/scenario-gen:sha-56c45c1`

4. **Web UI:**
   - **Service Name:** `gemini-live-eval-web`
   - **Revision:** `gemini-live-eval-web-00078-v58`
   - **Image:** `us-central1-docker.pkg.dev/account-pocs/gemini-live-eval-images/web:sha-56c45c1`
   - **Endpoint URL:** `https://gemini-live-eval-web-1018963165306.us-central1.run.app` (HTTP 200 OK)

---

## Verified End-to-End Benchmark Execution

- **Validated Trial ID:** `e2e-live-trial-1787665630`
- **GCS Artifacts Path:** `gs://gemini-live-eval-artifacts-account-pocs/trials/e2e-run-validated-1787666081/e2e-live-trial-1787665630/`
- **Acoustic Perturbations:** Background noise mixed (`noise-cafe-10db` @ 10 dB SNR) + scripted user barge-in (`bargein-natural-p20`)
- **EVA-P Perceptual Realism Score:** `0.8168`
  - Biological Acoustic Presence (BAP): `0.9243`
  - Micro-Timing Naturalness Score (MTNS): `0.8000`
  - Vocoder Artifact Index Clean Score: `0.7931` (VAI: `0.2069`)
  - Prosodic Entrainment Index (PEI): `0.7500`
- **Audio Forensics Verification:**
  - Zero DC offset (`dc_dbfs = -123.87 dBFS`)
  - Zero unpadded digital silence / zero click-pops
  - Continuous Comfort Noise Floor at $-55\text{ dBFS}$
  - Smooth raised-cosine barge-in decay window on interruption
