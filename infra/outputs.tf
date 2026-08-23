output "artifacts_bucket" {
  description = "GCS artifacts bucket name."
  value       = google_storage_bucket.artifacts.name
}

output "release_records_bucket" {
  description = "Versioned, non-expiring bucket for immutable deployment provenance."
  value       = google_storage_bucket.release_records.name
}

output "trials_topic" {
  description = "Pub/Sub trial queue topic."
  value       = google_pubsub_topic.trials.id
}

output "trials_subscription" {
  description = "Pub/Sub trial worker subscription."
  value       = google_pubsub_subscription.trials_worker.id
}

output "trials_dlq_topic" {
  description = "Pub/Sub dead-letter topic."
  value       = google_pubsub_topic.trials_dlq.id
}

output "sql_connection_name" {
  description = "Cloud SQL instance connection name (for the Cloud SQL connector)."
  value       = google_sql_database_instance.pg.connection_name
}

output "bigquery_dataset_id" {
  description = "BigQuery scores dataset ID."
  value       = google_bigquery_dataset.scores.dataset_id
}

output "artifact_registry_repo" {
  description = "Artifact Registry docker repository."
  value       = google_artifact_registry_repository.images.id
}

output "db_password_secret" {
  description = "Secret Manager secret holding the Postgres password."
  value       = google_secret_manager_secret.db_password.secret_id
}

output "service_account_emails" {
  description = "Per-service service account emails."
  value       = { for k, sa in google_service_account.sa : k => sa.email }
}
