# Phase 0 Human Action Checklist

**Date:** 2026-08-24
**Status:** Pending execution (all actions owner-TBD)

This checklist enumerates the five concrete human-driven actions required to close Phase 0 of the realism remediation (docs/realism-gap-analysis-2026-08-24.md §7 Steps 0.1–0.4). Each action includes specific commands, paths, and verifiable deliverables; none are automated or optional.

---

## Action 1: Record Reference Corpus (50–100 calls)

**Owner:** TBD  
**Target date:** TBD  
**Depends on:** docs/adr/0001-reference-tap-point.md (accepted)

**Goal:** Establish a real-world ground-truth corpus of trunk-tap telephone calls to calibrate the synthetic realism targets (docs/realism-gap-analysis-2026-08-24.md §7 Step 0.2 statistical gate).

**Deliverable:** GCS bucket `gs://<project>-eval-assets/reference-corpus/v1/` with:
- Minimum **50 calls** (recommended 100+) of team role-play dual-channel (stereo, 8 kHz μ-law) recordings.
- Each WAV named `<scenario_class>__<call_id>.wav` with companion `<scenario_class>__<call_id>.meta.json`.
- All metadata passes schema validation per docs/reference-corpus.md §3 (required fields: `scenario_class`, `scene`, `device`, `persona_notes`, `consent`).

**Runbook:** Follow docs/reference-corpus.md in full:
- §2: Set up Twilio Elastic SIP with dual-channel recording (`recordingChannels="dual"`) and CORS rule on the GCS bucket.
- §3–4: Record stereo WAVs with companion metadata JSON.
- §5: Assign caller and callee roles; callee reads scenario contracts from `scenarios/*.yaml`; caller improvises persona per notes.
- §6: Run `corpus_kpis.py` to extract KPIs and propose `TargetBand` updates for `libs/metrics/src/eval_metrics/realism_targets.py`.
- §7: Quality checklist before commit: stereo, 8 kHz, 16-bit PCM; duration 3–8 min; filename convention; no PII beyond scenario; consent field exactly `"team-internal"`.

**Verification:**
```bash
# Confirm GCS bucket exists and has v1 directory with at least 50 calls:
gsutil ls gs://<project>-eval-assets/reference-corpus/v1/ | wc -l
# Should output ≥100 (50 WAVs + 50 metadata JSONs)

# Run corpus KPIs (generates proposed target bands):
python scripts/corpus_kpis.py gs://<project>-eval-assets/reference-corpus/v1/ \
    --json corpus_kpis.json
```

---

## Action 2: Run P0 Baseline ABX Panel (≥5 listeners × 20 whole-call pairs)

**Owner:** TBD  
**Target date:** TBD  
**Depends on:** Action 1 (reference corpus), docs/adr/0001-reference-tap-point.md (accepted)

**Goal:** Establish a perceptual gate (realism-gap-analysis §7 Step 0.3) using blinded human ABX discrimination on whole calls.

**Deliverable:**
- Human ABX study sheet (CSV) with ≥5 trained listeners and ≥20 whole-call pairs (real from reference corpus, synthetic from recent trials).
- Study results file with per-listener answers and cue-tag annotations (tags from `scripts/abx_study.py` line 42–50: `timing`, `voice-identity`, `disfluency`, `scene`, `channel`, `reactions`, `content`, `other`).
- Published report `docs/abx/2026-Q3-baseline.md` with discrimination rate, 95% Wilson confidence interval, per-cue histogram, and identification of the top 3 cues that distinguish synthetic from real.

**Runbook:**
1. **Generate study sheet** from reference corpus (Action 1) and recent v3 synthetic bundles:
   ```bash
   # Fetch ≥20 real calls from reference corpus (sample scenario classes)
   # and ≥20 synthetic trials of matching scenario classes from artifacts/
   
   python scripts/abx_study.py artifacts/real artifacts/synthetic \
       --mode whole_call \
       --seed 0 \
       --out abx_study_2026q3.csv \
       --out-dir abx_study_wavs_2026q3/
   ```
   The `--mode whole_call` flag uses the `CUE_TAGS` tuple defined in scripts/abx_study.py (lines 42–50).

2. **Distribute study sheet** to ≥5 trained listeners (acoustics/speech background preferred) with instructions to:
   - Listen to each pair (A and B) blinded to which is real.
   - Choose which side (A or B) is the real human-to-human call.
   - Tag the primary cue that gave it away (one of the 8 CUE_TAGS values).

3. **Collect responses** into a completed study CSV with listener answers filled in.

4. **Run report gate** to compute discrimination rate:
   ```bash
   python scripts/abx_report.py abx_study_2026q3.csv abx_study_2026q3.key.csv \
       --max-rate 0.65
   ```
   This exits 0 if discrimination rate ≤ 0.65 (i.e., synthetic indistinguishable from real for ≥35% of trials).  
   Exit 1 and fails if discrimination > 0.65.

5. **Publish report** to `docs/abx/2026-Q3-baseline.md` with:
   - Total pairs and listeners.
   - Overall discrimination rate and Wilson CI.
   - Histogram of per-cue error counts (how many times each CUE_TAGS value appeared).
   - Top 3 discriminators and recommended backlog actions.

**Verification:**
```bash
# Confirm report was generated and gate passed:
test -f docs/abx/2026-Q3-baseline.md && \
grep -q "discrimination_rate.*0\.[0-6][0-9]" docs/abx/2026-Q3-baseline.md && \
echo "✓ Baseline passed (discrimination ≤ 0.65)"
```

---

## Action 3: Rotate/Retire Root Credentials (key.json Superuser SA)

**Owner:** TBD  
**Target date:** TBD  
**Prerequisite:** No blocking dependencies

**Goal:** Retire the workstation-level superuser service account key and establish a production-safe credential strategy (ADC or short-lived token).

**Context:** `key.json` is gitignored (`.gitignore` line 20) and absent from all git history. It contains the superuser Google Cloud service account key for the project. The risk is **workstation-level**: if a developer machine is compromised, an attacker has unrestricted access to all cloud resources. The mitigation is to:
- **Option A (ADC):** Rely on Application Default Credentials (gcloud auth application-default login) on dev machines; workstations run gcloud ADC, not a static key file. CI/Cloud Run use Workload Identity (WIF) with short-lived tokens.
- **Option B (short-lived key):** Generate a new service account with minimal scopes (e.g., read-only to eval assets, no write to production), rotate it monthly, and store it in a secrets manager (Google Secret Manager).

**Decision:** TBD by team security policy. Document the chosen approach in a `.env.example` or internal runbook (do not commit key.json itself).

**Deliverable:**
- Confirmation that the old `key.json` is deleted from the workstation and has never been committed to git.
- Evidence that all CI/CD workflows and local development are using either ADC (recommended) or short-lived credentials.
- If Option B: A new service account with scoped permissions, rotated credentials, and documentation in the team runbook.

**Verification:**
```bash
# Confirm key.json is gitignored and never in history:
git log --all --full-history -- key.json | wc -l
# Should output: 0

# Confirm it is not in the working tree (or is a placeholder):
if [ -f key.json ]; then \
  head -1 key.json | grep -q "example\|placeholder\|REDACTED" && \
  echo "✓ key.json is a placeholder (safe)"; \
else \
  echo "✓ key.json not present (safe)"; \
fi
```

---

## Action 4: Run One Digest-Recorded Deploy End-to-End

**Owner:** TBD  
**Target date:** TBD  
**Prerequisite:** WIF placeholders filled in `.github/workflows/deploy.yml`; repository protection enabled on `production` environment.

**Goal:** Validate the full release pipeline (tag → verify → build → push → approve → deploy → verify deployed).

**Context:** The release flow is:
1. `scripts/verify_release_ready.py` — checks source code quality and design-history integrity.
2. `git tag v<version>` and `git push --tags` — triggers `.github/workflows/deploy.yml`.
3. `.github/workflows/deploy.yml` `production` environment approval step — requires manual GitHub approval (protected environment).
4. `scripts/verify_deployed_release.py` — polls Cloud Run to confirm the new release is live and answering requests.

**WIF placeholders (currently unfilled):** Lines 35–36 of `.github/workflows/deploy.yml`:
```yaml
WIF_PROVIDER: ${{ vars.WIF_PROVIDER }}       # e.g., projects/123456789/locations/global/workloadIdentityPools/...
WIF_SERVICE_ACCOUNT: ${{ vars.WIF_SERVICE_ACCOUNT }}  # e.g., gh-actions@project.iam.gserviceaccount.com
```
These must be populated in the repository variables before the deploy workflow can authenticate to Google Cloud.

**Deliverable:** A successful end-to-end release cycle that:
- Triggers via tag push.
- Passes source verification.
- Builds and pushes the OCI image to Artifact Registry.
- Awaits GitHub approval on the production environment.
- Receives human approval (screenshot or log entry documenting approver and time).
- Deploys to Cloud Run with the new image.
- Passes post-deploy verification (new release is live and responding).

**Runbook:**

1. **Ensure WIF is configured** in repository variables (Settings → Secrets and variables → Variables):
   ```
   WIF_PROVIDER = projects/<project-number>/locations/global/workloadIdentityPools/github/providers/github
   WIF_SERVICE_ACCOUNT = <github-actions-sa>@<project>.iam.gserviceaccount.com
   ```

2. **Create a test release tag** (e.g., v0.9.0-phase0-test):
   ```bash
   git tag -a v0.9.0-phase0-test -m "Phase 0 release verification"
   git push origin v0.9.0-phase0-test
   ```

3. **Monitor the GitHub Actions workflow:**
   - Go to Actions → filter by the tag (will show verify-release-ready, build-push, and deploy jobs).
   - Verify verify-release-ready passes (quality gates).
   - Verify build-push completes (image pushed to Artifact Registry with correct digest).
   - When deploy job reaches the `production` environment approval step, screenshot or note the pending approval state.

4. **Manually approve the production deployment** in GitHub (Actions → workflow → Environments → production → Review deployments). Document approver name and timestamp.

5. **Wait for deploy job to complete** and verify Cloud Run deployed the new image.

6. **Run post-deploy verification:**
   ```bash
   python scripts/verify_deployed_release.py \
       --release-id v0.9.0-phase0-test \
       --service-name gemini-live-eval-api \
       --region us-central1
   ```
   This should exit 0 if the service is live and responding with the expected release ID.

**Verification:**
```bash
# Confirm the release tag exists and was pushed:
git tag --list | grep v0.9.0-phase0-test

# Confirm the workflow completed (query GitHub API or check Actions UI manually):
gh run list --workflow=deploy.yml --limit 1 | grep completed

# Confirm the Cloud Run service is live:
gcloud run services describe gemini-live-eval-api --region us-central1 \
    --format='value(status.address)' | head -1
```

---

## Action 5: Capture ≥5 Fresh v3 Demo Bundles and Update Fixtures

**Owner:** TBD  
**Target date:** TBD  
**Prerequisite:** Infrastructure stable (Vertex gemini-live-2.5-flash-native-audio, v0.8.5+ recorder v3).

**Goal:** Replace legacy artifact bundles with fresh v3 recordings that represent the current recorder format and reflect realistic scenario diversity.

**Context:** All committed artifact bundles (live-trial-1..5, live-pert-combined) predate the v0.8 recorder; every replay is a heuristic reconstruction with alignment drift up to 17 seconds (finding §2.3). Fresh bundles are needed so that:
- The trial drill-down demo in the web UI plays a real v3 recording, not a reconstruction.
- The `clockTrueReplay.verify.test.ts` fixtures represent the current format.
- Developers can verify the full record/playback pipeline without re-running live trials.

**Scenario requirements:** Capture ≥5 bundles covering:
1. **clean** — no noise, no barge-in, nominal channel conditions.
2. **cafe-6** — background babble/noise SNR ~6 dB (moderate degradation).
3. **bargein-natural-p20** — caller barge-in (natural interrupt) ~20% confidence/intent.
4. **forced-underrun** — forced underrun via `GOVERNOR_LIVE_CAP` contention (starvation event).
5. **adversarial** — one of: heavy noise, rapid barge-ins, reconnect episode, server VAD yield, or goal-change mid-call.

**Deliverable:**
- ≥5 trial bundles in `artifacts/` (replacing live-trial-1..4; renaming live-trial-5 → legacy-reconstruction-demo with a README marker).
- Each bundle contains: `manifest.json` (with `format_version` and `timeline_origin_ms`), `user.wav`, `agent.wav`, `bus_events.jsonl`, and other v3 recorder artifacts.
- Updated `web/vite.config.ts` fixture list (comment noting the bundle names and scenario types).
- Updated `web/src/lib/clockTrueReplay.verify.test.ts` to reference the new fixtures and pass all alignment tests.
- Passing web test suite: `npm test --prefix web` ✓.

**Runbook:**

1. **Plan and schedule a live-trial run** with the five scenarios (or run scenarios in batch):
   ```bash
   # Example: run a small trial to generate a bundle in artifacts/live-trial-6/
   python scripts/run_live_trial.py \
       --scenario order-tracking \
       --seed 42 \
       --scene clean \
       --out artifacts/demo-clean/
   ```
   Repeat for cafe-6, bargein-natural-p20, forced-underrun, and adversarial scenarios. (Real scenarios and flags depend on current scripts/run_live_trial.py — verify exact flags with `python scripts/run_live_trial.py --help`.)

2. **Verify each bundle has v3 format:**
   ```bash
   for bundle in artifacts/demo-*/; do
     echo "Checking $bundle:"
     python -c "import json; m=json.load(open('$bundle/manifest.json')); \
       print('  format_version:', m.get('format_version')); \
       print('  timeline_origin_ms:', m.get('timeline_origin_ms'))"
   done
   ```
   All bundles should have `format_version` and `timeline_origin_ms` present.

3. **Backup and rename legacy bundles:**
   ```bash
   # Rename live-trial-1..4 to legacy or delete them:
   mv artifacts/live-trial-1 artifacts/legacy-live-trial-1
   mv artifacts/live-trial-2 artifacts/legacy-live-trial-2
   mv artifacts/live-trial-3 artifacts/legacy-live-trial-3
   mv artifacts/live-trial-4 artifacts/legacy-live-trial-4
   
   # Rename live-trial-5:
   mv artifacts/live-trial-5 artifacts/legacy-reconstruction-demo
   
   # Rename fresh bundles to live-trial-1..5:
   mv artifacts/demo-clean artifacts/live-trial-1
   mv artifacts/demo-cafe-6 artifacts/live-trial-2
   mv artifacts/demo-bargein-natural-p20 artifacts/live-trial-3
   mv artifacts/demo-forced-underrun artifacts/live-trial-4
   mv artifacts/demo-adversarial artifacts/live-trial-5
   ```

4. **Document legacy bundle in README:**
   ```bash
   cat >> artifacts/legacy-reconstruction-demo/README.md << 'EOF'
   # Legacy Reconstruction Demo
   
   This bundle (formerly live-trial-5) is a heuristic reconstruction from pre-v0.8 
   recorder artifacts. Alignment drift: ~2.3 s over 105 s trial.
   
   Replaced by fresh v3 bundles (live-trial-1..5) in phase0 remediation (2026-08-24).
   
   Kept for historical reference only; do not use for evaluation.
   EOF
   ```

5. **Update web fixtures in `web/vite.config.ts`:**
   - The fixture server (lines 19–38) already serves `/artifacts/*`; no code change needed.
   - Verify the bundle names in comments match the new live-trial-1..5 names.

6. **Update test fixtures in `web/src/lib/clockTrueReplay.verify.test.ts`:**
   - Line 41: Update `LEGACY_BUNDLES` tuple to include the new bundle names:
     ```typescript
     const LEGACY_BUNDLES = ['live-trial-1', 'live-trial-2', 'live-trial-3', 'live-trial-4', 'live-trial-5'] as const
     ```
   - Add test cases for each bundle (examples at lines 218–268).
   - Verify all have `manifest.json`, `bus_events.jsonl`, and `user.wav`.

7. **Run web tests:**
   ```bash
   npm test --prefix web
   ```
   All alignment tests should pass without heuristic drift warnings.

8. **Verify bundles are in git:**
   ```bash
   git status artifacts/
   ```
   (Note: `artifacts/` is not gitignored, so bundles are tracked. Confirm they will fit within GitHub's repo size limits; consider LFS if needed.)

**Verification:**
```bash
# Confirm new bundles exist and have v3 format:
for i in 1 2 3 4 5; do
  test -f artifacts/live-trial-$i/manifest.json && \
  test -f artifacts/live-trial-$i/user.wav && \
  test -f artifacts/live-trial-$i/bus_events.jsonl && \
  echo "✓ live-trial-$i is v3 format" || echo "✗ live-trial-$i is missing files"
done

# Confirm legacy bundle is renamed and documented:
test -d artifacts/legacy-reconstruction-demo && \
test -f artifacts/legacy-reconstruction-demo/README.md && \
echo "✓ legacy-reconstruction-demo documented"

# Run web test suite and confirm alignment tests pass:
npm test --prefix web 2>&1 | grep -E "PASS|FAIL"
```

---

## Notes

- All actions are sequential dependencies: Action 1 → Action 2 → Action 3 (parallel) → Action 4 → Action 5.
- Action 3 (credentials) has no technical blocker; it can be started immediately but does not block Actions 4–5.
- Action 5 (demo bundles) depends on infrastructure stability; if live trials are unreliable, defer until Action 1 reference corpus has established baseline reliability.
- Each action requires explicit sign-off from the owner before proceeding to the next; no automatic gate.
- Owner assignments and target dates must be filled in before Phase 0 begins; this document serves as the tracking tool.

---

## Decision Log

**2026-08-24:** ADR 0001 accepted. Phase 0 human actions enumerated and documented. No automation added to `scripts/nightly_smoke.sh`; all demo-bundle capture is manual (item 5 above) to ensure intentional scenario selection and fresh v3 format validation.
