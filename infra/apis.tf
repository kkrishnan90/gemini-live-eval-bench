# Enable all Google APIs the bench depends on.
# disable_on_destroy = false: never turn services off when tearing down the
# skeleton — other workloads in the project may rely on them.

locals {
  services = [
    "aiplatform.googleapis.com",       # Vertex AI (Live API, Gemini, Gemini-TTS)
    "texttospeech.googleapis.com",     # Cloud TTS (Chirp 3: HD fallback)
    "speech.googleapis.com",           # Speech-to-Text v2 (WER / diagnostics)
    "pubsub.googleapis.com",           # Trial queue + DLQ
    "sqladmin.googleapis.com",         # Cloud SQL Postgres
    "storage.googleapis.com",          # GCS artifacts bucket
    "bigquery.googleapis.com",         # Scores dataset
    "run.googleapis.com",              # Cloud Run services + jobs (Phase 12)
    "artifactregistry.googleapis.com", # Container images
    "secretmanager.googleapis.com",    # DB password, other secrets
    "iap.googleapis.com",              # Identity-Aware Proxy in front of the LB
    "compute.googleapis.com",          # External HTTPS LB (NEGs, backends, certs)
    "monitoring.googleapis.com",       # Alert policies, dashboards, log metrics
    "cloudbuild.googleapis.com",       # CI/CD builds
  ]
}

resource "google_project_service" "services" {
  for_each = toset(local.services)

  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}
