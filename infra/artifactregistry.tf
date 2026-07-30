# Artifact Registry docker repo for all service/job images
# (api, orchestrator, trial-worker, web, scenario-gen, judge-pipeline).

resource "google_artifact_registry_repository" "images" {
  repository_id = "${var.prefix}-images"
  project       = var.project_id
  location      = var.region
  format        = "DOCKER"
  description   = "Container images for the Live Eval Bench Cloud Run services and jobs."

  depends_on = [google_project_service.services]
}
