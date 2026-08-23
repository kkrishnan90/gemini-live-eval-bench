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

Push a reviewed `v*` tag or explicitly dispatch the canonical release
workflow. The workflow refuses dirty or remotely unavailable source, runs the
full release-quality matrix, and builds all four images from `github.sha`.
Buildx outputs—not tags—supply the four OCI digests recorded in
`release-candidate.json` and `release.tfvars.json`.

There is no supported manual Docker/Cloud Build release path. A readable
`sha-<commit>` label is published for registry navigation, but Terraform and
the deployed-state verifier use only `@sha256:<digest>` references.

### 1.3 Enable the services

After the protected `production` environment approval, the workflow runs:

```sh
terraform -chdir=infra plan -input=false \
  -var-file=../release.tfvars.json -out=tfplan
terraform -chdir=infra apply -input=false tfplan
```

`release.tfvars.json` is generated in the same job as the build digest record;
operators must not hand-edit it.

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
   Configure `enable_lb`, `lb_domain`, and `iap_allowed_members` in the
   reviewed production Terraform variables. The release workflow still owns
   `enable_services` and all image digests.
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

`infra/backend.tf` pins production state to
`gs://gemini-live-eval-tfstate-account-pocs/live-eval-bench`. Bootstrap this
bucket once, outside Terraform, because a root module cannot safely create the
bucket that stores its own state:

```sh
gcloud storage buckets create gs://gemini-live-eval-tfstate-account-pocs \
  --location=us-central1 --uniform-bucket-level-access
gcloud storage buckets update gs://gemini-live-eval-tfstate-account-pocs \
  --versioning
gcloud storage buckets describe gs://gemini-live-eval-tfstate-account-pocs \
  --format='value(versioning.enabled)'
# required output: True
```

If local state already exists, inspect and back it up, then run
`terraform -chdir=infra init -migrate-state`. Never create a fresh remote
state over an existing deployment.

---

## 3. CI/CD {#cicd-setup}

`.github/workflows/deploy.yml` is the sole release pipeline: source preflight
→ four same-SHA builds → **`production` environment approval** → digest-bound
Terraform apply → authoritative Cloud Run verification → immutable release
record publication.

One-time setup (all documented in the workflow header):

1. Workload Identity Federation pool + GitHub OIDC provider, restricted to
   this repository.
2. Deployer SA `gemini-live-eval-deployer@account-pocs` with
   `artifactregistry.writer` + Terraform-apply roles, bound via
   `roles/iam.workloadIdentityUser`.
3. Set repository variables `WIF_PROVIDER` and `WIF_SERVICE_ACCOUNT`. The
   deployer needs Artifact Registry writer, the reviewed Terraform roles,
   access to the versioned state bucket, and object create/read/update access
   to `gemini-live-eval-releases-account-pocs`.
4. GitHub → Settings → Environments → `production`: require reviewers, prevent
   self-review, and restrict deployment branches/tags to the reviewed release
   policy. These settings are part of the release boundary even though GitHub
   stores them outside YAML.
5. Keep the workflow concurrency group `production-release` enabled with
   `cancel-in-progress: false`; it serializes apply/verify/publish end to end.

`latest.json` means **most recently published**, not highest semantic version.
Queued dispatches publish in queue order.

### 3.1 Verify deployed state and roll back

Read and verify current production without changing it:

```sh
gcloud storage cp \
  gs://gemini-live-eval-releases-account-pocs/latest.json release-record.json
uv run python scripts/verify_deployed_release.py \
  --record release-record.json --project account-pocs --region us-central1 \
  --prefix gemini-live-eval
```

To roll back, download the selected immutable
`gs://gemini-live-eval-releases-account-pocs/<release-id>/index.json`, derive
`release.tfvars.json` from its four recorded digests, then review a Terraform
plan:

```sh
uv run python scripts/release_record.py terraform-vars \
  --record selected-release.json --output release.tfvars.json
terraform -chdir=infra plan -input=false \
  -var-file=../release.tfvars.json -out=rollback.tfplan
```

Apply that saved plan through the protected production procedure. Never
resolve or re-use a tag. After apply, run the verifier again and publish a new
rollback release record referencing both the selected record and the release
being replaced. Until the automated rollback-record command lands, rollback
requires two-person review; do not improvise a raw `gcloud run deploy`.

If someone manually changes `latest.json` while a release is running, its
generation precondition fails after the immutable per-release record is
written. Do not overwrite the pointer blindly: verify both records and either
re-run the guarded publication or allow the next reviewed release to supersede
it.

### 3.2 Harness evidence score boundary

`harness-evidence-v1` treats the declared expected-tool set as the complete
tool-access contract. Every tolerated name/argument shape must appear in the
scenario, with `required=false` for optional reads or writes. Any undeclared or
wrong-argument call blocks terminal resolution, even if it is read-only or the
provider later cancels it. Cancellation revokes positive result evidence and
rolls back journaled DB effects; it does not erase the attempted invocation.

This is a score-interpretation boundary from historical lanes, which could
finish successfully after harmless-but-undeclared reads. Do not compare their
pass rates directly with `harness-evidence-v1` without labeling the evidence
contract version. Fix an over-strict scenario by declaring a genuinely tolerated
shape optional, never by weakening the runtime invariant.

### 3.3 Candidate corpus and series boundary

The Commit 8 corpus under `qualification/condition-evidence/` is development
conformance evidence only. Its report carries
`release_verdict_authority=false`; it cannot qualify a release or justify a
headline threshold. Run it offline with the command in that directory's
README. A hash mismatch refuses the entire report—never salvage individual
rows from a partially verified bundle.

Every new run carries an instrument series key derived from the immutable
simulator-config hash plus the exact evidence contract, matcher, and
equivalence-table versions. Workers recompute and verify the key before
allocating clients or artifacts, and normal aggregation refuses keyed/unkeyed
or mixed-key results. When any evidence/matcher/table version changes, drain
in-flight messages before deploying the new consumer; old planned messages
will intentionally fail closed rather than execute under new semantics.

`condition_evidence_exhausted` is a candidate instrument-invalid outcome. It
is never a valid end or scoreable user abandonment: Gate 1 reruns it, and the
existing rerun cap eventually records `failed_infra` while preserving the
distinct end reason for candidate invalid-rate reporting.

The ordinary Run Designer is intentionally not a headline-qualification
surface. Gemini TTS remains its default legacy control. Its Live-native option
always creates a fresh, isolated experimental configuration: persistent
`function_tool`, `model_claim_experimental` / `model-claim-v1`, explicit VAD in
controlled mode, and transactional prefetch disabled. The UI cannot select
`harness_context` or `harness_evidence`; deliberate candidate qualification
continues through the separately reviewed scripts and API gates. Naturalistic
Live configurations may be saved for inspection but cannot be launched from
the designer.

There is currently no persisted Run Designer draft. The designer nevertheless
normalizes initialization and every backend switch through one pure default
constructor so a future draft loader cannot replay a stale harness/prefetch
payload. Any future local, session, or server draft restoration must use that
same normalization boundary.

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
5. Restore the real orchestrator by re-applying the existing Terraform
   configuration; image digests come from the current release tfvars. Preserve
   the reviewed `allow_unauthenticated` setting. Confirm database counts and
   seek both subscriptions once more before launching new work.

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
