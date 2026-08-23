# Live Eval Bench — Terraform

Terraform for the GCP foundation of the Live Eval Bench in project
**`account-pocs`**, region **`us-central1`**.

**Naming convention:** every named resource carries the prefix
`gemini-live-eval-` (service accounts, bucket, Pub/Sub topics/subscriptions,
Cloud SQL instance, Artifact Registry repo, secrets). Where dashes are illegal
(BigQuery dataset IDs) the underscore variant `gemini_live_eval_` is used
(`gemini_live_eval_scores`). One exception forced by GCP: service-account IDs
are capped at 30 characters, so the judge-pipeline SA's *account id* is
`gemini-live-eval-judge` (full name in its display name).

## Scope

Two layers in one root module:

- **Phase-0 skeleton** (always applied): APIs, service accounts + IAM, GCS
  artifacts bucket, Pub/Sub trial queue + DLQ, Cloud SQL Postgres, BigQuery
  scores dataset, Artifact Registry, Secret Manager, and monitoring
  (`monitoring.tf`, `enable_monitoring = true` by default — log-based
  metrics, DLQ/5xx/failure-rate alerts, dashboard; set `notification_email`
  to get notified).
- **Phase-12 runtime** (`cloudrun.tf`, `lb.tf`), gated behind
  `enable_services` / `enable_lb` (both **default `false`**, so a plain
  apply of the skeleton is unchanged until images exist in Artifact
  Registry): Cloud Run services `gemini-live-eval-api`, `-orchestrator`,
  `-web`, Cloud Run job `-scenario-gen`, plus the external HTTPS LB + IAP.

### Phase-12 deployable decisions

- **trial-worker is NOT a separate deployable.** `trial_worker` is an
  in-process library consumed by the orchestrator's Pub/Sub consumer
  (`orchestrator.consumer.default_trial_runner` wires `TrialWorker` directly
  — "the orchestrator shells into the same process for now"). Its service
  account and IAM bindings are kept: they become live if/when the worker is
  split out for scale (spec §13.1 topology).
- **judge-pipeline is deferred.** Gate + metric judges currently run inside
  the orchestrator consumer via `eval_gate`; `services/judge-pipeline/` is an
  empty placeholder directory. A standalone Cloud Run Job (re-scoring stored
  artifacts for a run id via `eval_metrics`/`eval_judges`) is a **Phase-12
  followup**, not shipped here — it needs a real replay entrypoint, not a
  trivial wrapper. Its SA/IAM also remain in place.
- **orchestrator entrypoint:** `python -m orchestrator` runs the always-on
  Pub/Sub pull consumer and its `$PORT` health listener. Trial worker, gate,
  scoring, and GCS upload execute in-process under the governor.
- The Phase-0 project-level `roles/run.invoker` placeholder for the
  orchestrator is now **automatically tightened**: with
  `enable_services = true` it is replaced by resource-level
  `run.invoker` bindings on the specific services/jobs (`cloudrun.tf`).

### Enabling the runtime

Full deploy order (base apply → build/push images → enable → IAP consent →
smoke) lives in `docs/runbook.md`. Short form:

```sh
terraform apply                                             # skeleton only
# The canonical release workflow writes release.tfvars.json from the four
# image digests produced by its own build. Never hand-enter mutable tags.
terraform apply -var-file=release.tfvars.json \
  -var allow_unauthenticated=true
```

`release.tfvars.json` contains `enable_services=true` and the exact
`sha256:<64 hex>` digest for `api`, `orchestrator`, `scenario_gen`, and `web`.
Terraform rejects service enablement if any digest is absent or malformed.

**Manual prerequisite for the LB/IAP** (`enable_lb = true`): the project
needs an OAuth consent screen ("brand") — Console → APIs & Services → OAuth
consent screen → user type *Internal* — before IAP can be enabled on the
backend services. Terraform deliberately does not manage the brand. Also set
`lb_domain` and `iap_allowed_members`, then point the domain's A record at
the `lb_ip` output.

## Prerequisites

- Terraform >= 1.7
- A pre-created, versioned GCS backend bucket named
  `gemini-live-eval-tfstate-account-pocs`; `infra/backend.tf` deliberately
  does not bootstrap the bucket that stores its own state.
- An identity with access to `account-pocs` (Owner or at minimum Project IAM
  Admin + Service Usage Admin + the various resource admins):

  ```sh
  gcloud auth login
  gcloud auth application-default login
  gcloud config set project account-pocs
  ```

Verify the state safety invariant before any production plan:

```sh
gcloud storage buckets describe gs://gemini-live-eval-tfstate-account-pocs \
  --format='value(versioning.enabled)'
# required output: True
```

## Apply order

Everything is wired with dependencies, so a single apply works:

```sh
cd infra
cp terraform.tfvars.example terraform.tfvars   # optional; defaults suffice
terraform init
terraform plan
terraform apply
```

Effective ordering inside that apply:

1. `google_project_service.*` — API enablement (`disable_on_destroy = false`).
2. Service accounts, bucket, Pub/Sub topics, BigQuery dataset, Artifact
   Registry, Secret Manager secret.
3. Subscriptions (need topics), Cloud SQL instance → database → user →
   secret version, resource-level IAM bindings (need the resources).

Note: freshly enabled APIs can take a minute to propagate; if a first apply
fails with a "API not enabled / not ready" error, simply re-run
`terraform apply`.

## Notable choices

- **Cloud SQL:** `POSTGRES_16`, `db-custom-2-8192` (a `db-f1-micro`
  alternative is commented in `sql.tf`). Public IP with an **empty**
  authorized-networks list — no direct connections possible; services use
  the Cloud SQL connector via `roles/cloudsql.client`. Private IP is a
  follow-up once VPC plumbing exists. `deletion_protection = true`.
- **Bucket lifecycle:** Nearline at 30 days, delete at 180 days (spec §13.2).
- **Trial queue:** 600 s ack deadline (trials run 4–6 min), dead-letter to
  `gemini-live-eval-trials-dlq` after 5 delivery attempts.
- **IAM:** least privilege, resource-level wherever the API supports it
  (bucket, topic, subscription, dataset, secret, SA-on-itself token creator
  for the api's signed URLs). Project-level only for `aiplatform.user`,
  `cloudsql.client`, `speech.client`, and the temporary `run.invoker`.

## Sanity check after apply

`scripts/check_vertex_access.py` (repo root) performs a hello-Gemini ADC
check against Vertex:

```sh
GOOGLE_CLOUD_PROJECT=account-pocs GOOGLE_CLOUD_LOCATION=us-central1 \
  python scripts/check_vertex_access.py
```
