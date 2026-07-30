# Live Eval Bench

An **EVA-Bench-style, end-to-end evaluation platform for audio-to-audio voice agents** built on
`gemini-live-2.5-flash-native-audio` (Vertex AI), using only Google Cloud first-party models.

You bring a use case — system instructions, tool definitions, a domain overview. The bench
generates scenarios, runs **full spoken bot-to-bot conversations** against your agent, and scores
them on accuracy and experience across repeated trials, accents, and background noise.

Transcript-only evaluation is deliberately not enough here: it cannot see a misspoken confirmation
code, a talked-over caller, or a noise-induced mishearing. Every conversation is simulated,
recorded, and judged **in the audio domain**.

> **Authoritative spec:** [`docs/live-eval-bench-gcp-reference.md`](docs/live-eval-bench-gcp-reference.md) ·
> **Operations:** [`docs/runbook.md`](docs/runbook.md) ·
> **Current state:** [`status.md`](status.md)

---

## What it measures

| Dimension | Metrics | Question answered |
|---|---|---|
| **EVA-A** (Accuracy) | Task Completion, Faithfulness, Speech Fidelity | Did the agent do the right thing and say true things, out loud, correctly? |
| **EVA-X** (Experience) | Turn-Taking, Conversation Progression, Conciseness | Did the conversation feel purposeful, brief, and naturally timed? |
| **Diagnostic** | Auth Success, Response Latency, Speakability, STT WER, Tool Call Validity, Key-Entity Transcription | Where exactly did it break, and why? |

Results are reported over k repeated trials as **pass@1** (average), **pass@k** (ceiling), and
**pass^k** (reliability). The gap between the last two is the deployment-readiness signal most
benchmarks never surface.

Four design rules shape the whole system:

1. **Determinism where possible.** Task completion is a hash comparison against a per-trial
   scenario database, not a judgment. Tools are deterministic mocks. Turn-taking is computed from
   timestamps.
2. **Validate the simulator before scoring the agent.** A drifting user simulator corrupts every
   downstream number, so every conversation passes a validation gate first; failures regenerate
   and are never scored.
3. **Multi-trial by default.** k ≥ 3 always, k = 5 for clean release baselines.
4. **Server-side credentials only.** Browsers never talk to Vertex; all model access flows through
   backend services using Application Default Credentials.

---

## Architecture

```mermaid
flowchart LR
  subgraph Sim["Conversation simulation (per trial)"]
    US["User simulator<br/>Gemini 3.5 Flash brain<br/>+ Chirp 3 HD voice"]
    VA["Agent under test<br/>gemini-live-2.5-flash-native-audio"]
    TE["Tool executor<br/>deterministic mocks"]
    US <-->|"bot-to-bot audio over the bus"| VA
    VA --> TE
  end
  Sim --> ART[("Artifacts<br/>GCS: wav + jsonl")]
  ART --> GATE["Validation gate<br/>regenerate on failure"]
  GATE --> JUDGE["Judges + deterministic metrics"]
  JUDGE --> AGG["Aggregation<br/>pass@1 / pass@k / pass^k"]
  AGG --> WEB["React SPA"]
```

On GCP, the **API** (FastAPI) owns REST/WebSocket and run CRUD; the **orchestrator** consumes a
Pub/Sub trial queue, enforces a concurrency **governor**, and runs the trial worker in-process;
**scenario-gen** is a Cloud Run Job. State lives in Cloud SQL Postgres, artifacts in GCS, and
scores export to BigQuery.

Two topology details worth knowing before you read the Terraform: `trial-worker` is a library the
orchestrator imports rather than a separate deployable, and `services/judge-pipeline/` is an empty
placeholder — gate and metric judges currently run inside the orchestrator consumer.

### Repository layout

```
services/   api · orchestrator · trial-worker (lib) · scenario-gen · judge-pipeline (placeholder)
libs/       audiobus · mocks · judges · metrics · aggregation · gate · schemas
web/        React 18 + Vite SPA (six screens, ending in the trial drill-down)
infra/      Terraform for the whole GCP footprint
datasets/   noise beds · calibration sets · persona library
scripts/    smoke test, dev-stack bootstrap, Vertex access check
docs/       spec, runbook, bring-your-use-case guide, samples
```

The backend is Python end to end — the Live API exists only in `google-genai`'s async Python
client (`client.aio.live`), and a single language keeps schemas and metrics shared.

---

## Prerequisites

| Tool | Version | Needed for |
|---|---|---|
| Python | ≥ 3.12 | backend |
| [`uv`](https://docs.astral.sh/uv/) | ≥ 0.11 | workspace and dependency management |
| Node.js | ≥ 22 | web SPA |
| Docker + Compose | any recent | local emulator stack, image builds |
| Terraform | ≥ 1.5 | cloud deploy |
| `gcloud` CLI | recent | auth, Artifact Registry, Cloud Run |

Anything that touches real models also needs a GCP project with Vertex AI enabled and Application
Default Credentials:

```sh
gcloud auth application-default login
gcloud config set project <your-project>
uv run python scripts/check_vertex_access.py     # verifies ADC can reach Vertex
```

---

## Quick start (local, no GCP)

```sh
cp .env.example .env          # defaults already target the local emulator stack
make dev                      # Postgres + fake-GCS + Pub/Sub emulator, then bootstrap topics
make test                     # Python unit tests (integration tests excluded)
make lint                     # ruff
```

`make dev` waits for health checks and creates the Pub/Sub topics and subscriptions, so it is safe
to re-run. Tear down with `make dev-down`, tail logs with `make dev-logs`.

Run the API and the SPA in two terminals:

```sh
# terminal 1 — API on :8000
uv sync --all-packages
uv run uvicorn --factory api.app:create_app --host 0.0.0.0 --port 8000

# terminal 2 — SPA on :5173, proxies /api and the monitor WebSocket to :8000
cd web && npm install && npm run dev
```

The SPA also has an **artifacts fixture mode**: `web/vite.config.ts` serves the repo's real trial
bundles at `/artifacts/*`, so the trial drill-down screen demos without the full stack running.
See [`web/README.md`](web/README.md).

Web tests and build:

```sh
cd web
npm test -- --run
npm run build        # tsc -b && vite build
npm run lint         # oxlint
```

Unit tests never call Vertex. Tests marked `integration` do — run them with `make test-integration`
once ADC is configured.

---

## Deploying to Google Cloud

The Terraform is staged so each step is independently safe. What follows is the condensed path;
the authoritative version with rationale is [`docs/runbook.md`](docs/runbook.md) §1.

Conventions baked in: region `us-central1`, and every resource prefixed `gemini-live-eval-` (the
underscore variant `gemini_live_eval_` where dashes are illegal, such as BigQuery dataset IDs).

### 1. Base apply — foundation, no services yet

```sh
cd infra
cp terraform.tfvars.example terraform.tfvars    # set project_id, region, prefix
terraform init
terraform apply                                 # enable_services defaults to false
```

This creates the APIs, five service accounts and their IAM bindings, the artifacts bucket, the
Pub/Sub trial queue and DLQ, Cloud SQL Postgres, the BigQuery scores dataset, an Artifact Registry
repo, the database password secret, and monitoring (log-based metrics, alerts, dashboard). Set
`notification_email` in `terraform.tfvars` if you actually want to be paged.

**Before the first CI apply, migrate state to a versioned GCS backend** — `infra/` uses local
state today. Runbook §2 has the backend block.

### 2. Build and push images

Backend images build from the **repo root** (uv workspace context); the web image builds from
`web/`.

```sh
gcloud auth configure-docker us-central1-docker.pkg.dev
AR=us-central1-docker.pkg.dev/<project>/gemini-live-eval-images
TAG=v0.6.0

docker build -f services/api/Dockerfile          -t $AR/api:$TAG .
docker build -f services/orchestrator/Dockerfile -t $AR/orchestrator:$TAG .
docker build -f services/scenario-gen/Dockerfile -t $AR/scenario-gen:$TAG .
docker build                                     -t $AR/web:$TAG web/

for img in api orchestrator scenario-gen web; do docker push $AR/$img:$TAG; done
```

### 3. Enable the services

```sh
terraform apply -var enable_services=true -var image_tag="$TAG" \
  -var allow_unauthenticated=true
```

This creates the `api`, `orchestrator`, and `web` Cloud Run services plus the `scenario-gen` job,
and swaps the orchestrator's project-level `run.invoker` placeholder for resource-level bindings.

**On `allow_unauthenticated=true`:** this POC intentionally keeps the API and web public, and
Terraform owns both ingress and the `allUsers` invoker bindings — so always pass the flag, or
successive applies will fight each other. The orchestrator stays internal-only. Note that a public
API which spends Vertex and Gemini quota is a real cost exposure; put it behind IAP (step 4) for
anything beyond a short-lived demo.

### 4. Optional — HTTPS load balancer and IAP

IAP requires an OAuth consent screen ("brand"), which must be created **manually, once per
project** (Console → APIs & Services → OAuth consent screen → Internal). Terraform deliberately
does not manage it. Then:

```sh
terraform apply -var enable_services=true -var image_tag="$TAG" \
  -var enable_lb=true -var lb_domain=evalbench.example.com \
  -var 'iap_allowed_members=["group:eval-team@example.com"]'
```

Point the `lb_domain` A record at the `lb_ip` output; the managed certificate provisions roughly
15–60 minutes after DNS resolves.

### 5. Smoke-test the deployment

```sh
GOOGLE_CLOUD_PROJECT=<project> GOOGLE_CLOUD_LOCATION=us-central1 \
  bash scripts/nightly_smoke.sh
```

One seeded scenario, one trial, capped at 120 s of conversation. It exits 0 only if the trial ends
with `goal_resolved` or `cannot_fulfill`. Schedule it nightly (Cloud Scheduler → Cloud Run job) —
this is the drift canary that catches SDK and model behavior changes before they silently shift
your scores.

### CI/CD

[`.github/workflows/deploy.yml`](.github/workflows/deploy.yml): pushing a `v*` tag builds and
pushes all four images, waits on a **`production` environment approval gate**, then applies
Terraform with that tag. The one-time setup — a Workload Identity Federation pool restricted to
this repository, a deployer service account, `WIF_PROVIDER` and `WIF_SERVICE_ACCOUNT` filled into
the workflow env, and required reviewers on the `production` environment — is documented in the
workflow header and runbook §3.

Rollback is re-running the workflow from an older tag, or applying locally with the previous
`image_tag`.

---

## Model pins

These are deliberate and load-bearing. Do **not** substitute `gemini-2.5-flash` or
`gemini-2.5-pro` for any simulator, generation, or judge call — scores stop being comparable
across runs.

| Purpose | Model |
|---|---|
| Agent under evaluation | `gemini-live-2.5-flash-native-audio` (Vertex, `us-central1`) |
| Simulator brain and Flash judges | `gemini-3.5-flash`, `thinking_level=HIGH` |
| Pro judges, scenario review and stress | `gemini-3.1-pro-preview`, `thinking_level=HIGH` |
| Simulated caller speech | Cloud TTS `hi-IN-Chirp3-HD-Aoede` |

Text models use the Vertex **global** endpoint; the Live native-audio session uses
**`us-central1`**. Judge prompts and thresholds are versioned rows in Cloud SQL rather than
environment variables, so every run records exactly what judged it.

---

## Cost and quota

The agent-under-test Live API dominates spend: audio runs at roughly 25 tokens per second, and
**each turn re-bills the entire accumulated context**, including the system instruction. Practical
levers, biggest first:

1. Keep system instructions lean — cost grows superlinearly with instruction size × conversation length.
2. Cap conversation length (a 600 s hard timeout is already enforced; smoke uses 120 s).
3. Use k=3 while iterating, k=5 only for release gates.
4. Subsample perturbation scenarios, holding the subset fixed across configs so deltas stay comparable.
5. Judge only gate-passing trials — this is the design, not an oversight.
6. Between runs, set `-var orchestrator_min_instances=0`; api and web already scale to zero.

**The governor, not Cloud Run autoscaling, is the throttle** (`GOVERNOR_LIVE_CAP=1` in this
deployment). Alert at 70% headroom, and never raise the governor cap and the instance count in the
same change — one variable per run, or regressions aren't attributable.

---

## Operations

[`docs/runbook.md`](docs/runbook.md) is the real reference; it covers stopping and cleaning an
evaluation, DLQ drains, rerun storms, and the judge-κ calibration canary. Two rules worth
repeating here:

- **Raw trial artifacts are immutable.** Metrics must be replayable from stored artifacts.
  Re-scoring a past run after a metric fix is a supported path; scored trials are never re-run in
  place.
- **`failed_infra` is run health, never a quality score.** Don't let it leak into pass rates.

---

## Security

- **No credentials belong in this repository.** `key.json`, `.env`, `*.pem`, and service-account
  JSON are gitignored. Use ADC locally and Workload Identity Federation in CI.
- Browsers never hold model credentials; all Vertex access is server-side.
- Migrating the remaining `key.json` usage to Workload Identity Federation is tracked as open
  operational work in [`status.md`](status.md).

---

## Further reading

| Document | What it covers |
|---|---|
| [`docs/live-eval-bench-gcp-reference.md`](docs/live-eval-bench-gcp-reference.md) | Authoritative architecture spec — metrics, simulation runtime, schemas, judge prompts |
| [`docs/bring-your-use-case.md`](docs/bring-your-use-case.md) | Onboarding your own agent: input contract, system instructions, tool definitions |
| [`docs/runbook.md`](docs/runbook.md) | Deploy order, CI/CD, quota governance, incident playbooks, cost levers |
| [`docs/samples/`](docs/samples/) | Worked example — a Hindi-language rider-support agent |
| [`infra/README.md`](infra/README.md) | Terraform layout, naming conventions, deployable decisions |
| [`web/README.md`](web/README.md) | SPA stack, screens ↔ routes, artifact bundle format |
| [`status.md`](status.md) · [`findings.md`](findings.md) | Current deployment state, release notes, evaluation findings |

Background reading: EVA-Bench (ServiceNow, arXiv 2605.13841), included here as
[`EvaBench.pdf`](EvaBench.pdf).
