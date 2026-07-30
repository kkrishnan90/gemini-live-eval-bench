# BigQuery: flattened scores for longitudinal analytics.
# Dataset IDs disallow dashes, hence the underscore prefix variant.

resource "google_bigquery_dataset" "scores" {
  dataset_id  = "${local.prefix_underscore}_scores"
  project     = var.project_id
  location    = "US"
  description = "Live Eval Bench flattened trial/run scores for longitudinal analytics."

  delete_contents_on_destroy = false

  depends_on = [google_project_service.services]
}
