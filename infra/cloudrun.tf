# Cloud Run services + jobs (Phase 12, spec §13).
#
# Everything here is gated on var.enable_services (default false) so a plain
# apply of the Phase-0 skeleton stays a no-op until images exist in Artifact
# Registry. Deploy order: base apply -> build/push images (CI or manual) ->
# apply -var enable_services=true -var-file=<digest-bound-release.tfvars.json>.
#
# Deployables (see infra/README.md "Phase 12" for the rationale):
#   * ${prefix}-api           Cloud Run service (FastAPI, IAP-fronted via LB)
#   * ${prefix}-orchestrator  Cloud Run service (Pub/Sub pull loop, CPU always on)
#   * ${prefix}-web           Cloud Run service (nginx static SPA)
#   * ${prefix}-scenario-gen  Cloud Run job (§6 pipeline)
# NOT deployables: trial-worker (in-process lib inside the orchestrator
# consumer) and judge-pipeline (runs inside the consumer via eval_gate;
# a standalone re-scoring job is a documented followup).

variable "image_digests" {
  description = "Immutable sha256 OCI digest for each deployable component. Required when enable_services=true."
  type        = map(string)
  default = {
    api          = ""
    orchestrator = ""
    scenario_gen = ""
    web          = ""
  }

  validation {
    condition = setequals(
      toset(keys(var.image_digests)),
      toset(["api", "orchestrator", "scenario_gen", "web"]),
    )
    error_message = "image_digests must contain exactly api, orchestrator, scenario_gen, and web."
  }

  validation {
    condition = alltrue([
      for digest in values(var.image_digests) :
      digest == "" || can(regex("^sha256:[0-9a-f]{64}$", digest))
    ])
    error_message = "Every non-empty image digest must be sha256 followed by 64 lowercase hex characters."
  }
}

variable "enable_services" {
  description = "Deploy the Cloud Run services/jobs. Keep false until images exist in Artifact Registry."
  type        = bool
  default     = false
}

variable "orchestrator_min_instances" {
  description = "Min instances for the orchestrator pull loop (1 = always-on consumer while runs execute)."
  type        = number
  default     = 1
}

locals {
  image_base = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}"
  release_components = toset([
    "api",
    "orchestrator",
    "scenario_gen",
    "web",
  ])
  release_image_digests_valid = alltrue([
    for component in local.release_components :
    can(regex("^sha256:[0-9a-f]{64}$", lookup(var.image_digests, component, "")))
  ])
  images = {
    api          = "${local.image_base}/api@${var.image_digests.api}"
    orchestrator = "${local.image_base}/orchestrator@${var.image_digests.orchestrator}"
    web          = "${local.image_base}/web@${var.image_digests.web}"
    scenario_gen = "${local.image_base}/scenario-gen@${var.image_digests.scenario_gen}"
  }
  # asyncpg URL through the Cloud SQL connector's unix socket mount.
  # The password is intentionally NOT in the URL: services read the
  # DB_PASSWORD env (Secret Manager reference) at startup.
  database_url = "postgresql+asyncpg://${google_sql_user.evalbench.name}@localhost/${google_sql_database.evalbench.name}?host=/cloudsql/${google_sql_database_instance.pg.connection_name}"
}

# ---------------------------------------------------------------------------
# api — REST + WebSocket, scales to zero.
# ---------------------------------------------------------------------------

resource "google_cloud_run_v2_service" "api" {
  count = var.enable_services ? 1 : 0

  name     = "${var.prefix}-api"
  project  = var.project_id
  location = var.region
  # Reached only through the LB + IAP (or authenticated developer calls).
  ingress = var.allow_unauthenticated ? "INGRESS_TRAFFIC_ALL" : "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER"

  template {
    service_account = google_service_account.sa["api"].email
    timeout         = "3600s" # live-monitor WebSocket sessions

    scaling {
      min_instance_count = 0
      max_instance_count = 5
    }

    volumes {
      name = "cloudsql"
      cloud_sql_instance {
        instances = [google_sql_database_instance.pg.connection_name]
      }
    }

    containers {
      image = local.images.api

      ports {
        container_port = 8080
      }

      volume_mounts {
        name       = "cloudsql"
        mount_path = "/cloudsql"
      }

      env {
        name  = "DATABASE_URL"
        value = local.database_url
      }
      env {
        name = "DB_PASSWORD"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.db_password.secret_id
            version = "latest"
          }
        }
      }
      env {
        # App-level IAP header check only makes sense behind the real IAP
        # front door; public POC access (allow_unauthenticated) disables it.
        name  = "ENABLE_IAP"
        value = var.allow_unauthenticated ? "0" : "1"
      }
      env {
        name  = "ARTIFACTS_BUCKET"
        value = google_storage_bucket.artifacts.name
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        # Full job resource name for the §14 scenario-generation kickoff
        # (POST /scenarios/generate -> JobsClient.run_job with GEN_* env
        # overrides). Unset => the API runs in dev mode (triggered: false).
        name  = "SCENARIO_GEN_JOB_NAME"
        value = google_cloud_run_v2_job.scenario_gen[0].id
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
      }
    }
  }

  depends_on = [google_project_service.services]

  lifecycle {
    precondition {
      condition     = local.release_image_digests_valid
      error_message = "enable_services requires immutable sha256 digests for all four deployables."
    }
  }
}

# ---------------------------------------------------------------------------
# orchestrator — Pub/Sub pull consumer; trial-worker runs in-process here.
# CPU always allocated (cpu_idle = false): the pull loop does work outside
# request handling. min 1 instance while runs execute.
# ---------------------------------------------------------------------------

resource "google_cloud_run_v2_service" "orchestrator" {
  count = var.enable_services ? 1 : 0

  name     = "${var.prefix}-orchestrator"
  project  = var.project_id
  location = var.region
  ingress  = "INGRESS_TRAFFIC_INTERNAL_ONLY"

  template {
    service_account = google_service_account.sa["orchestrator"].email
    timeout         = "3600s"
    # One consumer per instance; the concurrency governor (not autoscaling)
    # is the true trial throttle (spec §13.3).
    max_instance_request_concurrency = 10

    scaling {
      min_instance_count = var.orchestrator_min_instances
      # GOVERNOR_LIVE_CAP is per instance. Keep one instance unless the
      # project-wide Live-session budget is raised deliberately with this.
      max_instance_count = var.orchestrator_max_instances
    }

    volumes {
      name = "cloudsql"
      cloud_sql_instance {
        instances = [google_sql_database_instance.pg.connection_name]
      }
    }

    containers {
      image = local.images.orchestrator

      ports {
        container_port = 8080
      }

      volume_mounts {
        name       = "cloudsql"
        mount_path = "/cloudsql"
      }

      env {
        name  = "DATABASE_URL"
        value = local.database_url
      }
      env {
        name = "DB_PASSWORD"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.db_password.secret_id
            version = "latest"
          }
        }
      }
      env {
        name  = "TRIALS_SUBSCRIPTION"
        value = google_pubsub_subscription.trials_worker.id
      }
      env {
        name  = "TRIALS_TOPIC"
        value = google_pubsub_topic.trials.id
      }
      env {
        name  = "ARTIFACTS_BUCKET"
        value = google_storage_bucket.artifacts.name
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }
      env {
        # google-genai Vertex Live regional endpoint. Authentication is ADC
        # from the Cloud Run service account; no AI Studio API key is used.
        name  = "LIVE_API_LOCATION"
        value = var.region
      }
      env {
        name  = "SIMULATOR_LIVE_ENABLED"
        value = tostring(var.simulator_live_enabled)
      }
      env {
        # CPU-heavy trial concurrency remains one; Live connection occupancy
        # is governed separately below.
        name  = "GOVERNOR_TRIAL_CAP"
        value = "1"
      }
      env {
        # A native caller trial owns the evaluated-agent and primary-caller
        # sessions and may temporarily own one serialized prefetch session.
        name  = "GOVERNOR_LIVE_CAP"
        value = "3"
      }

      resources {
        # Trials decode/encode PCM in-process: give it headroom.
        limits = {
          cpu    = "2"
          memory = "4Gi"
        }
        cpu_idle          = false # always-on CPU for the pull loop
        startup_cpu_boost = true
      }
    }
  }

  depends_on = [google_project_service.services]

  lifecycle {
    precondition {
      condition     = local.release_image_digests_valid
      error_message = "enable_services requires immutable sha256 digests for all four deployables."
    }
  }
}

# ---------------------------------------------------------------------------
# web — static SPA behind the same LB + IAP.
# ---------------------------------------------------------------------------

resource "google_cloud_run_v2_service" "web" {
  count = var.enable_services ? 1 : 0

  name     = "${var.prefix}-web"
  project  = var.project_id
  location = var.region
  ingress  = var.allow_unauthenticated ? "INGRESS_TRAFFIC_ALL" : "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER"

  template {
    # nginx only serves static files and makes zero GCP calls, but Cloud Run
    # requires an identity; run as the api SA rather than the over-privileged
    # default compute SA. (A dedicated no-role SA is a possible refinement.)
    service_account = google_service_account.sa["api"].email

    scaling {
      min_instance_count = 0
      max_instance_count = 3
    }

    containers {
      image = local.images.web

      ports {
        container_port = 8080
      }

      env {
        name  = "API_UPSTREAM"
        value = google_cloud_run_v2_service.api[0].uri
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "512Mi"
        }
      }
    }
  }

  depends_on = [google_project_service.services]

  lifecycle {
    precondition {
      condition     = local.release_image_digests_valid
      error_message = "enable_services requires immutable sha256 digests for all four deployables."
    }
  }
}

# ---------------------------------------------------------------------------
# scenario-gen — Cloud Run job; args supplied per execution
# (gcloud run jobs execute ${prefix}-scenario-gen --args="--input,...").
# ---------------------------------------------------------------------------

resource "google_cloud_run_v2_job" "scenario_gen" {
  count = var.enable_services ? 1 : 0

  name     = "${var.prefix}-scenario-gen"
  project  = var.project_id
  location = var.region

  template {
    template {
      service_account = google_service_account.sa["scenario_gen"].email
      timeout         = "3600s"
      # The job writes durable state under one GEN_JOB_ID. Retrying the whole
      # container can reset a failed row to running and repeat inserts; model
      # calls perform their own bounded retries inside scenario-gen instead.
      max_retries = 0

      volumes {
        name = "cloudsql"
        cloud_sql_instance {
          instances = [google_sql_database_instance.pg.connection_name]
        }
      }

      containers {
        image = local.images.scenario_gen
        # Kickoff path: env-driven job module (GEN_JOB_ID/GEN_CONTRACT_GCS
        # overrides from the API), NOT the file-based CLI the image defaults to.
        command = ["python", "-m", "scenario_gen.job"]

        volume_mounts {
          name       = "cloudsql"
          mount_path = "/cloudsql"
        }

        env {
          name  = "GOOGLE_CLOUD_PROJECT"
          value = var.project_id
        }
        env {
          # The job writes scenarios + generation_jobs rows (scenario_gen.dbsink)
          # through the Cloud SQL connector socket, same URL shape as the api.
          name  = "DATABASE_URL"
          value = local.database_url
        }
        env {
          name = "DB_PASSWORD"
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.db_password.secret_id
              version = "latest"
            }
          }
        }
        env {
          # Contract download source (gs://$ARTIFACTS_BUCKET/generations/...).
          name  = "ARTIFACTS_BUCKET"
          value = google_storage_bucket.artifacts.name
        }

        resources {
          limits = {
            cpu    = "1"
            memory = "2Gi"
          }
        }
      }
    }
  }

  depends_on = [google_project_service.services]

  lifecycle {
    precondition {
      condition     = local.release_image_digests_valid
      error_message = "enable_services requires immutable sha256 digests for all four deployables."
    }
  }
}

# ---------------------------------------------------------------------------
# IAM tightening (closes the Phase-0 TODO in iam.tf): orchestrator invokes
# only the specific services/jobs, resource-level. The project-level
# run.invoker placeholder is dropped as soon as the services exist.
# ---------------------------------------------------------------------------

resource "google_cloud_run_v2_service_iam_member" "orchestrator_invokes_api" {
  count = var.enable_services ? 1 : 0

  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.api[0].name
  role     = "roles/run.invoker"
  member   = google_service_account.sa["orchestrator"].member
}

# run.developer (not invoker): run_job with container env overrides needs
# run.jobs.runWithOverrides, which roles/run.invoker does not carry.
resource "google_cloud_run_v2_job_iam_member" "api_runs_scenario_gen" {
  count = var.enable_services ? 1 : 0

  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_job.scenario_gen[0].name
  role     = "roles/run.developer"
  member   = google_service_account.sa["api"].member
}


# POC/testing public access (allow_unauthenticated=true). Removed when the
# LB + IAP front door takes over.
resource "google_cloud_run_v2_service_iam_member" "api_public" {
  count    = var.enable_services && var.allow_unauthenticated ? 1 : 0
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.api[0].name
  role     = "roles/run.invoker"
  member   = "allUsers"
}

resource "google_cloud_run_v2_service_iam_member" "web_public" {
  count    = var.enable_services && var.allow_unauthenticated ? 1 : 0
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.web[0].name
  role     = "roles/run.invoker"
  member   = "allUsers"
}
