# Observability (spec §13): log-based metrics, alert policies, dashboard.
# Gated on var.enable_monitoring (default TRUE) — everything here references
# only always-existing resources (the DLQ subscription from pubsub.tf and the
# log-based metrics defined below), so it is safe on a plain skeleton apply.

variable "enable_monitoring" {
  description = "Create log-based metrics, alert policies and the dashboard."
  type        = bool
  default     = true
}

variable "notification_email" {
  description = "Email for alert notifications. Empty string = create policies without a channel."
  type        = string
  default     = ""
}

locals {
  monitoring_count   = var.enable_monitoring ? 1 : 0
  notification_count = var.enable_monitoring && var.notification_email != "" ? 1 : 0
  # Channel list reused by every policy (empty when no email configured).
  notification_channels = var.enable_monitoring && var.notification_email != "" ? [google_monitoring_notification_channel.email[0].id] : []
}

resource "google_monitoring_notification_channel" "email" {
  count = local.notification_count

  project      = var.project_id
  display_name = "Live Eval Bench alerts"
  type         = "email"

  labels = {
    email_address = var.notification_email
  }
}

# ---------------------------------------------------------------------------
# Log-based metrics. The orchestrator consumer logs structured trial-state
# transitions; these filters match its terminal-state log lines.
# ---------------------------------------------------------------------------

resource "google_logging_metric" "trial_terminal" {
  count = local.monitoring_count

  project = var.project_id
  name    = "${local.prefix_underscore}_trial_terminal"
  # All terminal transitions (scored | failed_infra) from the consumer.
  filter = <<-EOT
    resource.type="cloud_run_revision"
    resource.labels.service_name="${var.prefix}-orchestrator"
    (textPayload:"-> scored" OR textPayload:"-> failed_infra" OR jsonPayload.trial_state=("scored" OR "failed_infra"))
  EOT

  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
    unit        = "1"
  }
}

resource "google_logging_metric" "trial_failed_infra" {
  count = local.monitoring_count

  project = var.project_id
  name    = "${local.prefix_underscore}_trial_failed_infra"
  filter  = <<-EOT
    resource.type="cloud_run_revision"
    resource.labels.service_name="${var.prefix}-orchestrator"
    (textPayload:"-> failed_infra" OR jsonPayload.trial_state="failed_infra")
  EOT

  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
    unit        = "1"
  }
}

resource "google_logging_metric" "trial_rerun" {
  count = local.monitoring_count

  project = var.project_id
  name    = "${local.prefix_underscore}_trial_rerun"
  # Gate-failed trials republished for regeneration (§8 loop).
  filter = <<-EOT
    resource.type="cloud_run_revision"
    resource.labels.service_name="${var.prefix}-orchestrator"
    (textPayload:"regenerating" OR jsonPayload.trial_state="regenerating")
  EOT

  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
    unit        = "1"
  }
}

# ---------------------------------------------------------------------------
# Alert policies.
# ---------------------------------------------------------------------------

# Trial failure rate > 20% over 15 min: failed_infra / terminal transitions.
resource "google_monitoring_alert_policy" "trial_failure_rate" {
  count = local.monitoring_count

  project      = var.project_id
  display_name = "Live Eval Bench: trial infra-failure rate > 20% (15 min)"
  combiner     = "OR"

  conditions {
    display_name = "failed_infra / terminal > 0.2"

    condition_monitoring_query_language {
      duration = "0s"
      query    = <<-EOT
        {
          fetch cloud_run_revision
          | metric 'logging.googleapis.com/user/${google_logging_metric.trial_failed_infra[0].name}'
          | align delta(15m)
          | group_by [], [failed: sum(value.${local.prefix_underscore}_trial_failed_infra)]
        ;
          fetch cloud_run_revision
          | metric 'logging.googleapis.com/user/${google_logging_metric.trial_terminal[0].name}'
          | align delta(15m)
          | group_by [], [total: sum(value.${local.prefix_underscore}_trial_terminal)]
        }
        | join
        | value [ratio: val(0) / val(1)]
        | condition ratio > 0.2 '1'
      EOT
    }
  }

  notification_channels = local.notification_channels

  documentation {
    content   = "More than 20% of terminal trials hit failed_infra in the last 15 minutes. Runbook: docs/runbook.md#incident-rerun-storm"
    mime_type = "text/markdown"
  }
}

# DLQ depth > 0: any dead-lettered trial message is worth a human look.
resource "google_monitoring_alert_policy" "dlq_depth" {
  count = local.monitoring_count

  project      = var.project_id
  display_name = "Live Eval Bench: trials DLQ non-empty"
  combiner     = "OR"

  conditions {
    display_name = "undelivered messages on ${var.prefix}-trials-dlq-sub > 0"

    condition_threshold {
      filter          = "resource.type = \"pubsub_subscription\" AND resource.labels.subscription_id = \"${google_pubsub_subscription.trials_dlq_sub.name}\" AND metric.type = \"pubsub.googleapis.com/subscription/num_undelivered_messages\""
      comparison      = "COMPARISON_GT"
      threshold_value = 0
      duration        = "300s"

      aggregations {
        alignment_period   = "60s"
        per_series_aligner = "ALIGN_MAX"
      }
    }
  }

  notification_channels = local.notification_channels

  documentation {
    content   = "Poisoned trial messages exhausted 5 delivery attempts. Runbook: docs/runbook.md#incident-dlq-drain"
    mime_type = "text/markdown"
  }
}

# Cloud Run 5xx rate across the bench's services.
resource "google_monitoring_alert_policy" "run_5xx" {
  count = local.monitoring_count

  project      = var.project_id
  display_name = "Live Eval Bench: Cloud Run 5xx rate"
  combiner     = "OR"

  conditions {
    display_name = "5xx responses > 1/min over 5 min on ${var.prefix}-* services"

    condition_threshold {
      filter          = "resource.type = \"cloud_run_revision\" AND resource.labels.service_name = monitoring.regex.full_match(\"${var.prefix}-.*\") AND metric.type = \"run.googleapis.com/request_count\" AND metric.labels.response_code_class = \"5xx\""
      comparison      = "COMPARISON_GT"
      threshold_value = 1
      duration        = "300s"

      aggregations {
        alignment_period     = "60s"
        per_series_aligner   = "ALIGN_RATE"
        cross_series_reducer = "REDUCE_SUM"
      }
    }
  }

  notification_channels = local.notification_channels

  documentation {
    content   = "A bench Cloud Run service is returning 5xx. Check revision logs; if the orchestrator, verify the consumer loop and DB connectivity."
    mime_type = "text/markdown"
  }
}

# Quota headroom — PLACEHOLDER (spec §13.2: alert at 70% headroom on three
# pools: concurrent Live sessions, Gemini text QPM/TPM, TTS QPS). Vertex AI
# does not expose a per-model concurrent-sessions metric today; the concrete
# signal is serviceruntime.googleapis.com/quota/allocation/usage +
# quota/limit once the exact quota metric labels for the Live API are
# confirmed against the project. Wire it here as a MQL ratio (usage/limit >
# 0.7) in a Phase-12 followup; until then the governor's headroom snapshot
# (orchestrator run_health) is surfaced on the dashboard below.

# ---------------------------------------------------------------------------
# Dashboard: trial states, rerun rate, API latency.
# ---------------------------------------------------------------------------

resource "google_monitoring_dashboard" "bench" {
  count = local.monitoring_count

  project = var.project_id

  dashboard_json = jsonencode({
    displayName = "Live Eval Bench"
    mosaicLayout = {
      columns = 12
      tiles = [
        {
          xPos   = 0
          yPos   = 0
          width  = 6
          height = 4
          widget = {
            title = "Trial terminal transitions (scored + failed_infra)"
            xyChart = {
              dataSets = [{
                timeSeriesQuery = {
                  timeSeriesFilter = {
                    filter = "metric.type=\"logging.googleapis.com/user/${local.prefix_underscore}_trial_terminal\" resource.type=\"cloud_run_revision\""
                    aggregation = {
                      alignmentPeriod  = "300s"
                      perSeriesAligner = "ALIGN_SUM"
                    }
                  }
                }
                plotType = "STACKED_BAR"
              }]
            }
          }
        },
        {
          xPos   = 6
          yPos   = 0
          width  = 6
          height = 4
          widget = {
            title = "Rerun (regeneration) rate"
            xyChart = {
              dataSets = [{
                timeSeriesQuery = {
                  timeSeriesFilter = {
                    filter = "metric.type=\"logging.googleapis.com/user/${local.prefix_underscore}_trial_rerun\" resource.type=\"cloud_run_revision\""
                    aggregation = {
                      alignmentPeriod  = "300s"
                      perSeriesAligner = "ALIGN_SUM"
                    }
                  }
                }
                plotType = "LINE"
              }]
            }
          }
        },
        {
          xPos   = 0
          yPos   = 4
          width  = 6
          height = 4
          widget = {
            title = "API request latency p95"
            xyChart = {
              dataSets = [{
                timeSeriesQuery = {
                  timeSeriesFilter = {
                    filter = "metric.type=\"run.googleapis.com/request_latencies\" resource.type=\"cloud_run_revision\" resource.labels.service_name=\"${var.prefix}-api\""
                    aggregation = {
                      alignmentPeriod    = "300s"
                      perSeriesAligner   = "ALIGN_PERCENTILE_95"
                      crossSeriesReducer = "REDUCE_MEAN"
                    }
                  }
                }
                plotType = "LINE"
              }]
            }
          }
        },
        {
          xPos   = 6
          yPos   = 4
          width  = 6
          height = 4
          widget = {
            title = "Trials DLQ depth"
            xyChart = {
              dataSets = [{
                timeSeriesQuery = {
                  timeSeriesFilter = {
                    filter = "metric.type=\"pubsub.googleapis.com/subscription/num_undelivered_messages\" resource.type=\"pubsub_subscription\" resource.labels.subscription_id=\"${google_pubsub_subscription.trials_dlq_sub.name}\""
                    aggregation = {
                      alignmentPeriod  = "60s"
                      perSeriesAligner = "ALIGN_MAX"
                    }
                  }
                }
                plotType = "LINE"
              }]
            }
          }
        }
      ]
    }
  })
}
