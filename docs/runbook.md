# Live Eval Bench — Operations Runbook

Project **`account-pocs`**, region **`us-central1`**, resource prefix
**`gemini-live-eval-`**. Spec references: `docs/live-eval-bench-gcp-reference.md`
(§13 deployment, §15 cost).

---

## 1. Deploy order (first bring-up)

The Terraform is staged so each step is independently safe:

### 1.1 Base apply (Phase-0 skeleton — no services)

```sh
cd infra
terraform init
terraform apply          # enable_services defaults to false: no Cloud Run yet
```

Creates: APIs, 5 service accounts + IAM, artifacts bucket, Pub/Sub trial
queue + DLQ, Cloud SQL Postgres (public IP, empty authorized networks,
connector-only), BigQuery scores dataset, Artifact Registry repo
`gemini-live-eval-images`, DB password secret, monitoring (log metrics,
alerts, dashboard — `enable_monitoring` defaults to true; set
`notification_email` in `terraform.tfvars` to actually get paged).

### 1.2 Build and push images

Either push a git tag `v*` (CI does everything, see §3) or manually:

```sh
gcloud auth configure-docker us-central1-docker.pkg.dev
AR=us-central1-docker.pkg.dev/account-pocs/gemini-live-eval-images
TAG=v0.3.4
docker build -f services/api/Dockerfile          -t $AR/api:$TAG .
docker build -f services/orchestrator/Dockerfile -t $AR/orchestrator:$TAG .
docker build -f services/scenario-gen/Dockerfile -t $AR/scenario-gen:$TAG .
docker build -t $AR/web:$TAG web/
docker push $AR/api:$TAG   # ... and the other three
```

All backend images build from the **repo root** (uv workspace context); web
builds from `web/`.

### 1.3 Enable the services

```sh
terraform apply -var enable_services=true -var image_tag="$TAG" \
  -var allow_unauthenticated=true
```

Creates the `api`, `orchestrator`, `web` Cloud Run services and the
`scenario-gen` job, and **automatically swaps the orchestrator's project-level
`run.invoker` placeholder for resource-level bindings** on the specific
services/jobs.

The POC intentionally keeps API and web public. Always pass
`allow_unauthenticated=true`; Terraform owns both ingress and the `allUsers`
invoker bindings. The orchestrator remains internal-only.

### 1.4 IAP consent + LB (manual prerequisite, then apply)

1. **Manual, once per project:** Console → APIs & Services → OAuth consent
   screen → user type **Internal**, title "Live Eval Bench", support email a
   group you own. (IAP cannot be enabled on a backend without this "brand";
   Terraform intentionally does not manage it.)
2. Then:

   ```sh
   terraform apply -var enable_services=true -var image_tag=v0.1.0 \
     -var enable_lb=true -var lb_domain=evalbench.example.com \
     -var 'iap_allowed_members=["group:eval-team@example.com"]'
   ```

3. Point the `lb_domain` A record at the `lb_ip` output; the managed cert
   provisions in ~15–60 min after DNS resolves.

### 1.5 Smoke

```sh
GOOGLE_CLOUD_PROJECT=account-pocs GOOGLE_CLOUD_LOCATION=us-central1 \
  bash scripts/nightly_smoke.sh
```

Passes only if the seeded trial ends with `goal_resolved` or
`cannot_fulfill`. Schedule it nightly (Cloud Scheduler → Cloud Run job, note
in the script header) — this is the §12.3 drift canary.

---

## 2. Terraform state {#terraform-state}

`infra/` uses **local state** today. Before the first CI apply, migrate to a
GCS backend:

```hcl
terraform {
  backend "gcs" {
    bucket = "gemini-live-eval-tfstate-account-pocs"  # create once, versioned
    prefix = "live-eval-bench"
  }
}
```

`terraform init -migrate-state`, commit, done.

---

## 3. CI/CD {#cicd-setup}

`.github/workflows/deploy.yml`: tag push `v*` → build+push the 4 images to
Artifact Registry (matrix, buildx cache) → **`production` environment
approval gate** → `terraform apply -var image_tag=<tag> -var
enable_services=true`.

One-time setup (all documented in the workflow header):

1. Workload Identity Federation pool + GitHub OIDC provider, restricted to
   this repository.
2. Deployer SA `gemini-live-eval-deployer@account-pocs` with
   `artifactregistry.writer` + Terraform-apply roles, bound via
   `roles/iam.workloadIdentityUser`.
3. Fill `WIF_PROVIDER` / `WIF_SERVICE_ACCOUNT` in the workflow env.
4. GitHub → Settings → Environments → `production` → require reviewers.

Rollback = re-run the workflow from an older tag, or locally
`terraform apply -var image_tag=<old-tag> -var enable_services=true`.

---

## 4. Quota governance (spec §13.2)

### 4.1 Production model pins

| Purpose | Model / service | Reasoning |
|---|---|---|
| Live agent under evaluation | `gemini-live-2.5-flash-native-audio` | Native-audio model; unchanged |
| Simulator brain and Flash judges | `gemini-3.5-flash` | `thinking_level=HIGH` |
| Pro judges and scenario review/stress | `gemini-3.1-pro-preview` | `thinking_level=HIGH` |
| Zomato simulated caller speech | Cloud TTS `hi-IN-Chirp3-HD-Aoede` | Audio synthesis only |

Do not substitute `gemini-2.5-flash` or `gemini-2.5-pro` for any text,
simulator, generation, or judge call. Text models use the Vertex `global`
endpoint; the Live native-audio session uses `us-central1`.

Three pools, tracked separately; **the governor, not Cloud Run autoscaling,
is the throttle**:

| Pool | Limit posture | Lever |
|---|---|---|
| Concurrent Live sessions | One in this deployment | `GOVERNOR_LIVE_CAP=1`; queued rows are not claimed until a permit is available |
| Gemini text QPM/TPM | Shared by judges + simulator brains; 5-judge fan-out × 100 trials is the real bottleneck | Judge QPS cap in governor; queue smooths bursts |
| TTS QPS | Simulator speech synthesis | TTS cap in governor |

Alert at **70% headroom**. The quota alert in `infra/monitoring.tf` is a
documented placeholder (Vertex doesn't expose a per-model concurrent-session
metric); until it's wired, watch the governor headroom on the live monitor
and the "Live Eval Bench" Cloud Monitoring dashboard. Never raise the
governor cap and instance count at the same time — change one variable per
run so regressions are attributable.

---

## 5. Incident playbook

### 5.0 Stop and clean an evaluation

1. Replace the orchestrator command temporarily so the Pub/Sub consumer is
   inert: `gcloud run services update gemini-live-eval-orchestrator
   --region=us-central1 --command=python --args=-m,http.server,8080`.
2. Seek both `gemini-live-eval-trials-worker` and
   `gemini-live-eval-trials-dlq-sub` to the current UTC timestamp. This drains
   messages from the stopped workload without deleting the topics.
3. In one Cloud SQL transaction, delete the targeted trials before their run.
   Delete only explicitly abandoned, unfinished, or terminal test runs; never
   sweep scored release evidence by age alone.
4. Remove the same targeted run prefix from GCS when its artifacts are test
   debris: `gs://gemini-live-eval-artifacts-account-pocs/trials/<run-id>/`.
5. Restore the real orchestrator with Terraform using the deployed image tag
   and `allow_unauthenticated=true`. Confirm database counts and seek both
   subscriptions once more before launching new work.

### 5.1 DLQ drain {#incident-dlq-drain}

Alert: *"trials DLQ non-empty"* — messages exhausted 5 delivery attempts.

1. Peek without acking:
   `gcloud pubsub subscriptions pull gemini-live-eval-trials-dlq-sub --limit=10 --format=json`
2. Classify from the payload's `trial_id` / `run_id` plus orchestrator logs:
   - **Malformed message / code bug** → fix, then replay: re-publish payloads
     to `gemini-live-eval-trials` and ack the DLQ copies.
   - **Persistent infra failure** (DB down, quota exhausted) → fix the cause;
     trials stuck `running`/`queued` are reclaimable — the consumer's claim
     CAS makes redelivery idempotent, so replaying is always safe.
3. Mark unrecoverable trials `failed_infra` via the API (or SQL) so runs can
   finalize; `failed_infra` is **run health, never a quality score**.
4. Confirm the alert clears (DLQ depth back to 0 on the dashboard).

### 5.2 Rerun storm {#incident-rerun-storm}

Alert: *"trial infra-failure rate > 20% (15 min)"*, or the monitor shows the
regeneration loop spinning (rerun counter cap = 3 per trial).

1. Distinguish the two storm types in the drill-down / logs:
   - `end_reason=sim_error` cluster → simulator-side (brain call hangs have a
     45 s timeout + retry; a spike usually means Gemini text quota or an
     endpoint incident).
   - Gate failures (behavioral-fidelity / user-speech-fidelity judge) →
     usually a bad scenario batch or a judge-prompt regression, not infra.
2. Check quota first: governor headroom, `429`/`RESOURCE_EXHAUSTED` in
   worker logs. If quota: **lower the governor cap** — do not retry harder.
3. Pause consumption with the inert-command procedure in §5.0 before the
   rerun multiplier (×1.25 expected) burns budget.
4. After the cause is fixed, requeue only `regenerating`/`failed_infra`
   trials; scored trials are never re-run in place (re-scoring from stored
   artifacts is the supported path instead).

### 5.3 Judge-κ canary {#incident-judge-kappa}

The calibration set runs in CI against pinned judges; a κ (agreement) drop
fails the build (§12.3). If the nightly/CI κ canary fails:

1. **Do not ship** new judge prompts or model versions; the build gate exists
   precisely for this.
2. Diff judge outputs on the calibration set vs the last green run — a model
   silent-update shows as a broad, uniform shift; a prompt bug shows as a
   category-local shift.
3. Pin judges to the previous model version (judge prompts + thresholds are
   **versioned config in Cloud SQL rows, not env vars** — every run records
   exactly what judged it), re-run calibration.
4. If the model version is being force-deprecated, re-calibrate thresholds on
   the corrupted-sample synthesizer set before unpinning; treat cross-version
   score comparisons as suspect and mark affected runs.

---

## 6. Cost levers (spec §15)

Biggest first — the agent-under-test Live API dominates (audio ≈ 25
tokens/sec **and each turn re-bills the entire accumulated context including
the system instruction**):

1. **Keep system instructions lean** — superlinear cost with instruction size
   and conversation length; the bench's per-trial token cost (from
   `usage_metadata`) makes the effect visible per config.
2. **Cap conversation length** — 600 s hard timeout already enforced; smoke
   uses 120 s.
3. **k=3 for iteration, k=5 only for release gates.**
4. **Subsample perturbation scenarios** — fixed subset across configs so
   deltas stay comparable.
5. **Judge only gate-passing trials** — already the design; don't "fix" it.
6. Infra trims: api/web scale to zero; orchestrator `min_instances=0` between
   runs (`-var orchestrator_min_instances=0`); Cloud SQL can drop to
   `db-f1-micro` in a sandbox (commented in `sql.tf`); artifacts lifecycle
   already Nearline@30d / delete@180d.
7. Post-run, compare actuals vs the run designer's estimate (BigQuery) — the
   estimator self-corrects from history.
