# Artifacts bucket: WAVs (both channels), JSONL event logs, scenario DB
# snapshots. Trial ID = object prefix. Lifecycle per spec §13.2:
# Nearline at 30 d, delete at 180 d.

resource "google_storage_bucket" "artifacts" {
  name     = "${var.prefix}-artifacts-${var.project_id}"
  project  = var.project_id
  location = var.region

  uniform_bucket_level_access = true
  force_destroy               = false

  # The SPA fetches V4-signed artifact URLs (WAVs + JSONL) cross-origin for
  # the drill-down player; access control lives in the signature, so any
  # origin may read once signed.
  cors {
    origin          = ["*"]
    method          = ["GET", "HEAD", "OPTIONS"]
    response_header = ["Content-Type", "Content-Length", "Range", "Accept-Ranges"]
    max_age_seconds = 3600
  }

  versioning {
    # Evidence bundles retain generations so overwrites stay detectable until
    # the artifact lifecycle expires them. Release records live separately.
    enabled = true
  }

  lifecycle_rule {
    condition {
      age = 30
    }
    action {
      type          = "SetStorageClass"
      storage_class = "NEARLINE"
    }
  }

  lifecycle_rule {
    condition {
      age = 180
    }
    action {
      type = "Delete"
    }
  }

  depends_on = [google_project_service.services]
}

# Release provenance is not trial debris. Keep it in a separate, versioned
# bucket with no age-based deletion rule so rollback links cannot rot when the
# 180-day artifact-retention policy runs.
resource "google_storage_bucket" "release_records" {
  name     = "${var.prefix}-releases-${var.project_id}"
  project  = var.project_id
  location = var.region

  uniform_bucket_level_access = true
  force_destroy               = false

  versioning {
    enabled = true
  }

  depends_on = [google_project_service.services]
}
