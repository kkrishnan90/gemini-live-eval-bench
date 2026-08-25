# Live Eval Bench — Deployment Status

---

## Authoritative Deployment Record

- **GCP Project:** `account-pocs`
- **Region:** `us-central1`
- **Current Git Commit:** [`3c6c417`](https://github.com/kkrishnan90/gemini-live-eval-bench/commit/3c6c417) / [`0a727cf`](https://github.com/kkrishnan90/gemini-live-eval-bench/commit/0a727cf)
- **Deployed Image Tag:** `sha-0a727cf`
- **Deployment Date:** 2026-08-25
- **Status:** **ACTIVE & SERVING 100% TRAFFIC**

---

## Active Service Endpoints

1. **API Service:**
   - **Service Name:** `gemini-live-eval-api`
   - **Revision:** `gemini-live-eval-api-00075-fxk`
   - **Image:** `us-central1-docker.pkg.dev/account-pocs/gemini-live-eval-images/api:sha-0a727cf`
   - **Endpoint URL:** `https://gemini-live-eval-api-1018963165306.us-central1.run.app`
   - **Health Check:** `https://gemini-live-eval-api-1018963165306.us-central1.run.app/health` (`{"status":"ok"}`)

2. **Orchestrator Service:**
   - **Service Name:** `gemini-live-eval-orchestrator`
   - **Revision:** `gemini-live-eval-orchestrator-00118-ltq`
   - **Image:** `us-central1-docker.pkg.dev/account-pocs/gemini-live-eval-images/orchestrator:sha-0a727cf`
   - **Endpoint URL:** `https://gemini-live-eval-orchestrator-1018963165306.us-central1.run.app`

3. **Scenario Generation Job:**
   - **Job Name:** `gemini-live-eval-scenario-gen`
   - **Image:** `us-central1-docker.pkg.dev/account-pocs/gemini-live-eval-images/scenario-gen:sha-0a727cf`

4. **Web UI:**
   - **Service Name:** `gemini-live-eval-web`
   - **Revision:** `gemini-live-eval-web-00074-8m2`
   - **Image:** `us-central1-docker.pkg.dev/account-pocs/gemini-live-eval-images/web:sha-0a727cf`
   - **Endpoint URL:** `https://gemini-live-eval-web-1018963165306.us-central1.run.app` (HTTP 200 OK)

---

## Deployed Features
- **Dynamic Affective Simulation**: `AffectiveState` (Frustration, Confusion, Hurriedness, Relief) and decoupled goal invariants.
- **Acoustic Continuity Engine (ACRE)**: Continuous Comfort Noise ($-55\text{ dBFS}$), raised-cosine barge-in decay window ($150\text{--}250\text{ ms}$), and binaural spatial crossfeed.
- **Phone Perturbation Suite**: AMR-WB / G.711 A-law codec simulation, Gilbert-Elliott burst loss, VoIP jitter, and Ex-Gaussian FTO turn-taking.
- **EVA-P Perceptual Realism Metrics**: Prosodic Entrainment Index (PEI), Biological Acoustic Presence (BAP), Micro-Timing Naturalness Score (MTNS), Vocoder Artifact Index (VAI), and automated forensics CLI.
