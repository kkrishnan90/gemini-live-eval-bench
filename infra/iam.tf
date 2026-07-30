# Per-service service accounts, least privilege (spec §13.2).
# ADC everywhere; zero API keys. Resource-level IAM wherever the API allows.
#
# NOTE: GCP service-account account_ids are capped at 30 characters.
# "${prefix}-judge-pipeline" is 31, so its account_id is shortened to
# "${prefix}-judge" while keeping the full name in the display name.

locals {
  service_accounts = {
    api = {
      account_id   = "${var.prefix}-api"
      display_name = "Live Eval Bench: api service"
    }
    orchestrator = {
      account_id   = "${var.prefix}-orchestrator"
      display_name = "Live Eval Bench: run orchestrator"
    }
    trial_worker = {
      account_id   = "${var.prefix}-trial-worker"
      display_name = "Live Eval Bench: trial worker"
    }
    scenario_gen = {
      account_id   = "${var.prefix}-scenario-gen"
      display_name = "Live Eval Bench: scenario-gen job"
    }
    judge_pipeline = {
      account_id   = "${var.prefix}-judge" # 30-char limit; full name below
      display_name = "Live Eval Bench: judge-pipeline job"
    }
  }
}

resource "google_service_account" "sa" {
  for_each = local.service_accounts

  project      = var.project_id
  account_id   = each.value.account_id
  display_name = each.value.display_name
}

# ---------------------------------------------------------------------------
# Project-level bindings (only where no resource-level scope exists).
# ---------------------------------------------------------------------------

# Vertex AI (Live API, Gemini, Gemini-TTS) — no resource-level alternative.
resource "google_project_iam_member" "aiplatform_user" {
  # orchestrator included because the trial worker + gate judges run
  # IN-PROCESS in the orchestrator consumer (see infra/README.md).
  for_each = toset(["trial_worker", "judge_pipeline", "scenario_gen", "orchestrator"])

  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = google_service_account.sa[each.key].member
}

# Cloud SQL connector access — cloudsql.client is project-level by design.
resource "google_project_iam_member" "cloudsql_client" {
  for_each = toset(["api", "orchestrator", "trial_worker", "scenario_gen", "judge_pipeline"])

  project = var.project_id
  role    = "roles/cloudsql.client"
  member  = google_service_account.sa[each.key].member
}

# Speech-to-Text v2 for WER / diagnostic metrics.
resource "google_project_iam_member" "judge_speech_client" {
  project = var.project_id
  role    = "roles/speech.client"
  member  = google_service_account.sa["judge_pipeline"].member
}

# Orchestrator run.invoker — Phase 12 tightened the Phase-0 TODO: once the
# Cloud Run services exist (var.enable_services = true) the resource-level
# bindings in cloudrun.tf take over and this project-level placeholder is
# removed automatically.
resource "google_project_iam_member" "orchestrator_run_invoker" {
  count = var.enable_services ? 0 : 1

  project = var.project_id
  role    = "roles/run.invoker"
  member  = google_service_account.sa["orchestrator"].member
}

# Keep the existing state address stable now that the placeholder is counted.
moved {
  from = google_project_iam_member.orchestrator_run_invoker
  to   = google_project_iam_member.orchestrator_run_invoker[0]
}

# ---------------------------------------------------------------------------
# Resource-level bindings.
# ---------------------------------------------------------------------------

# Artifacts bucket: worker writes WAVs/logs; judge and api read them.
resource "google_storage_bucket_iam_member" "trial_worker_object_admin" {
  bucket = google_storage_bucket.artifacts.name
  role   = "roles/storage.objectAdmin"
  member = google_service_account.sa["trial_worker"].member
}

# The worker currently runs in-process inside the orchestrator service, so
# that runtime identity owns the actual trial uploads.
resource "google_storage_bucket_iam_member" "orchestrator_object_admin" {
  bucket = google_storage_bucket.artifacts.name
  role   = "roles/storage.objectAdmin"
  member = google_service_account.sa["orchestrator"].member
}

resource "google_storage_bucket_iam_member" "judge_object_viewer" {
  bucket = google_storage_bucket.artifacts.name
  role   = "roles/storage.objectViewer"
  member = google_service_account.sa["judge_pipeline"].member
}

# api reads artifacts AND writes generation contracts
# (gs://…/generations/{job_id}/contract.json for the §14 kickoff), so its
# former objectViewer is upgraded to bucket-level objectUser (read + create).
resource "google_storage_bucket_iam_member" "api_object_user" {
  bucket = google_storage_bucket.artifacts.name
  role   = "roles/storage.objectUser"
  member = google_service_account.sa["api"].member
}

# scenario-gen job downloads the contract the api uploaded.
resource "google_storage_bucket_iam_member" "scenario_gen_object_viewer" {
  bucket = google_storage_bucket.artifacts.name
  role   = "roles/storage.objectUser"
  member = google_service_account.sa["scenario_gen"].member
}

# api signs GCS URLs with its own identity via the IAM Credentials API:
# it needs tokenCreator on itself.
resource "google_service_account_iam_member" "api_self_token_creator" {
  service_account_id = google_service_account.sa["api"].name
  role               = "roles/iam.serviceAccountTokenCreator"
  member             = google_service_account.sa["api"].member
}

# Trial queue: api and orchestrator publish, trial-worker consumes.
# The api's production launch default (POST /runs?launch=true) publishes the
# fan-out messages directly to the trials topic; the orchestrator republishes
# on gate reruns.
resource "google_pubsub_topic_iam_member" "api_publisher" {
  project = var.project_id
  topic   = google_pubsub_topic.trials.name
  role    = "roles/pubsub.publisher"
  member  = google_service_account.sa["api"].member
}

resource "google_pubsub_topic_iam_member" "orchestrator_publisher" {
  project = var.project_id
  topic   = google_pubsub_topic.trials.name
  role    = "roles/pubsub.publisher"
  member  = google_service_account.sa["orchestrator"].member
}

resource "google_pubsub_subscription_iam_member" "trial_worker_subscriber" {
  project      = var.project_id
  subscription = google_pubsub_subscription.trials_worker.name
  role         = "roles/pubsub.subscriber"
  member       = google_service_account.sa["trial_worker"].member
}

# The trial worker runs IN-PROCESS inside the orchestrator consumer (see
# infra/README.md), so the orchestrator SA needs the subscription too.
resource "google_pubsub_subscription_iam_member" "orchestrator_subscriber" {
  project      = var.project_id
  subscription = google_pubsub_subscription.trials_worker.name
  role         = "roles/pubsub.subscriber"
  member       = google_service_account.sa["orchestrator"].member
}

# Scores dataset: judge-pipeline (aggregator stage) writes flattened scores.
resource "google_bigquery_dataset_iam_member" "judge_bq_data_editor" {
  project    = var.project_id
  dataset_id = google_bigquery_dataset.scores.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = google_service_account.sa["judge_pipeline"].member
}

# DB password secret: services that talk to Postgres read it at startup.
resource "google_secret_manager_secret_iam_member" "db_password_accessor" {
  for_each = toset(["api", "orchestrator", "trial_worker", "scenario_gen", "judge_pipeline"])

  project   = var.project_id
  secret_id = google_secret_manager_secret.db_password.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = google_service_account.sa[each.key].member
}
