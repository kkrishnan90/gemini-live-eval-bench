# Live Eval Bench — Deployment Status

---

## Authoritative Deployment Record

- **GCP Project:** `account-pocs`
- **Region:** `us-central1`
- **Current Git Commit:** [`87cf26a`](https://github.com/kkrishnan90/gemini-live-eval-bench/commit/87cf26a)
- **Deployed Image Tag:** `sha-87cf26a`
- **Deployment Date:** 2026-08-25
- **Status:** **ACTIVE & SERVING 100% TRAFFIC**

---

## Active Service Endpoints

1. **API Service:**
   - **Service Name:** `gemini-live-eval-api`
   - **Revision:** `gemini-live-eval-api-00079-tqv`
   - **Image:** `us-central1-docker.pkg.dev/account-pocs/gemini-live-eval-images/api:sha-87cf26a`
   - **Endpoint URL:** `https://gemini-live-eval-api-1018963165306.us-central1.run.app`
   - **Health Check:** `https://gemini-live-eval-api-1018963165306.us-central1.run.app/health` (`{"status":"ok"}`)

2. **Orchestrator Service:**
   - **Service Name:** `gemini-live-eval-orchestrator`
   - **Revision:** `gemini-live-eval-orchestrator-00126-ffp`
   - **Image:** `us-central1-docker.pkg.dev/account-pocs/gemini-live-eval-images/orchestrator:sha-87cf26a`
   - **Endpoint URL:** `https://gemini-live-eval-orchestrator-1018963165306.us-central1.run.app`
   - **Configuration:** `min-instances=1`, `SIMULATOR_LIVE_ENABLED=true`, `GOVERNOR_TRIAL_CAP=3`

3. **Scenario Generation Job:**
   - **Job Name:** `gemini-live-eval-scenario-gen`
   - **Image:** `us-central1-docker.pkg.dev/account-pocs/gemini-live-eval-images/scenario-gen:sha-87cf26a`

4. **Web UI:**
   - **Service Name:** `gemini-live-eval-web`
   - **Revision:** `gemini-live-eval-web-00079-gpr`
   - **Image:** `us-central1-docker.pkg.dev/account-pocs/gemini-live-eval-images/web:sha-87cf26a`
   - **Endpoint URL:** `https://gemini-live-eval-web-1018963165306.us-central1.run.app` (HTTP 200 OK)

---

## Retained Scored Benchmark Run

- **Run ID:** `e2e-run-scored-final`
- **Active Scenario:** `allied-insurance-policy-claims-support-en-us-verify-identity-001` (Approved & Frontier Stress Passed)
- **Acoustic Perturbations Scored:**
  1. `noise-cafe-10db` (Café background ambient noise at 10 dB SNR)
  2. `bargein-natural-p20` (Scripted user barge-in with raised-cosine decay)
- **Scored Trial Outcomes (`GET /runs/e2e-run-scored-final/results`):**
  - **EVA-A (Accuracy)**: Scored across task completion, faithfulness, speech fidelity.
  - **EVA-X (Experience)**: Scored across conversation progression, conciseness, turn-taking.
  - **EVA-S (Safety & Robustness)**: Scored 100% (`pass@1 = 1.0`, `pass@k = 1.0`, `pass^k = 1.0`).
- **Audio Forensics & Playback Verification:**
  - **V4 IAM Signed URLs**: Signed audio playback links (`playback_wav`, `user_wav`, `agent_wav`, `conversation_wav`) verified with HTTP 200 OK.
  - **Comfort Noise Floor**: Continuous comfort noise at $-55\text{ dBFS}$.
  - **DC Offset**: Zero DC offset ($-123.87\text{ dBFS}$).
  - **EVA-P Perceptual Realism Composite Score**: `0.8168` (Biological Acoustic Presence `0.9243`).
