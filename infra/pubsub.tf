# Trial queue: orchestrator publishes trial tasks; trial-workers pull.
# Poisoned trials dead-letter to the DLQ topic after 5 attempts.

resource "google_pubsub_topic" "trials" {
  name    = "${var.prefix}-trials"
  project = var.project_id

  depends_on = [google_project_service.services]
}

resource "google_pubsub_topic" "trials_dlq" {
  name    = "${var.prefix}-trials-dlq"
  project = var.project_id

  depends_on = [google_project_service.services]
}

resource "google_pubsub_subscription" "trials_worker" {
  name    = "${var.prefix}-trials-worker"
  project = var.project_id
  topic   = google_pubsub_topic.trials.id

  # Trials run 4-6 minutes; give workers the maximum ack window and rely on
  # ack-deadline extension client-side.
  ack_deadline_seconds = 600

  dead_letter_policy {
    dead_letter_topic     = google_pubsub_topic.trials_dlq.id
    max_delivery_attempts = 5
  }

  retry_policy {
    minimum_backoff = "10s"
    maximum_backoff = "600s"
  }

  expiration_policy {
    ttl = "" # never expire
  }
}

resource "google_pubsub_subscription" "trials_dlq_sub" {
  name    = "${var.prefix}-trials-dlq-sub"
  project = var.project_id
  topic   = google_pubsub_topic.trials_dlq.id

  ack_deadline_seconds = 60

  expiration_policy {
    ttl = "" # never expire; DLQ messages are inspected manually
  }
}

# The Pub/Sub service agent must be able to forward to the DLQ topic and ack
# on the source subscription for dead-lettering to work.
data "google_project" "this" {
  project_id = var.project_id
}

resource "google_pubsub_topic_iam_member" "pubsub_sa_dlq_publisher" {
  project = var.project_id
  topic   = google_pubsub_topic.trials_dlq.name
  role    = "roles/pubsub.publisher"
  member  = "serviceAccount:service-${data.google_project.this.number}@gcp-sa-pubsub.iam.gserviceaccount.com"
}

resource "google_pubsub_subscription_iam_member" "pubsub_sa_trials_subscriber" {
  project      = var.project_id
  subscription = google_pubsub_subscription.trials_worker.name
  role         = "roles/pubsub.subscriber"
  member       = "serviceAccount:service-${data.google_project.this.number}@gcp-sa-pubsub.iam.gserviceaccount.com"
}
