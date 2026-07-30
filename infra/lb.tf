# External HTTPS load balancer + Identity-Aware Proxy in front of web + api
# (spec §13.1). Gated on var.enable_lb (default false): it requires the Cloud
# Run services (enable_services=true) AND a one-time MANUAL prerequisite:
#
#   OAuth consent screen. IAP needs an OAuth consent screen ("brand") in the
#   project. Terraform can only manage a brand created by the same org-internal
#   flow, so configure it once by hand before enabling:
#     1. Console -> APIs & Services -> OAuth consent screen
#        (or: gcloud iap oauth-brands create
#              --application_title="Live Eval Bench"
#              --support_email=<group-or-you>@<org>)
#     2. Internal user type (org-only access).
#   With a brand in place, backend services can use IAP's Google-managed
#   OAuth client (enabled = true below) — no client id/secret in Terraform.
#
# DNS is also manual: point var.lb_domain's A record at the LB IP output.

variable "enable_lb" {
  description = "Create the external HTTPS LB + IAP in front of web and api. Requires enable_services and the manual OAuth consent screen."
  type        = bool
  default     = false
}

variable "lb_domain" {
  description = "Domain for the managed TLS certificate (e.g. evalbench.example.com). Required when enable_lb = true."
  type        = string
  default     = ""
}

variable "iap_allowed_members" {
  description = "Principals allowed through IAP (e.g. [\"group:eval-team@example.com\"])."
  type        = list(string)
  default     = []
}

locals {
  lb_count = var.enable_lb && var.enable_services ? 1 : 0
}

# Serverless NEGs pointing at the Cloud Run services.
resource "google_compute_region_network_endpoint_group" "web" {
  count = local.lb_count

  name                  = "${var.prefix}-web-neg"
  project               = var.project_id
  region                = var.region
  network_endpoint_type = "SERVERLESS"

  cloud_run {
    service = google_cloud_run_v2_service.web[0].name
  }
}

resource "google_compute_region_network_endpoint_group" "api" {
  count = local.lb_count

  name                  = "${var.prefix}-api-neg"
  project               = var.project_id
  region                = var.region
  network_endpoint_type = "SERVERLESS"

  cloud_run {
    service = google_cloud_run_v2_service.api[0].name
  }
}

# Backend services with IAP (Google-managed OAuth client).
resource "google_compute_backend_service" "web" {
  count = local.lb_count

  name                  = "${var.prefix}-web-backend"
  project               = var.project_id
  load_balancing_scheme = "EXTERNAL_MANAGED"
  protocol              = "HTTPS"

  backend {
    group = google_compute_region_network_endpoint_group.web[0].id
  }

  iap {
    enabled = true
  }
}

resource "google_compute_backend_service" "api" {
  count = local.lb_count

  name                  = "${var.prefix}-api-backend"
  project               = var.project_id
  load_balancing_scheme = "EXTERNAL_MANAGED"
  protocol              = "HTTPS"
  # Live-monitor WebSocket: give the backend a long drain/idle window.
  timeout_sec = 3600

  backend {
    group = google_compute_region_network_endpoint_group.api[0].id
  }

  iap {
    enabled = true
  }
}

# Who may pass IAP.
resource "google_iap_web_backend_service_iam_member" "web_accessors" {
  for_each = var.enable_lb && var.enable_services ? toset(var.iap_allowed_members) : toset([])

  project             = var.project_id
  web_backend_service = google_compute_backend_service.web[0].name
  role                = "roles/iap.httpsResourceAccessor"
  member              = each.value
}

resource "google_iap_web_backend_service_iam_member" "api_accessors" {
  for_each = var.enable_lb && var.enable_services ? toset(var.iap_allowed_members) : toset([])

  project             = var.project_id
  web_backend_service = google_compute_backend_service.api[0].name
  role                = "roles/iap.httpsResourceAccessor"
  member              = each.value
}

# IAP's service agent must be able to invoke the Cloud Run services.
# (Well-known service-agent address; data.google_project.this is in pubsub.tf.
# If a fresh project has never touched IAP, trigger agent creation once with:
# gcloud beta services identity create --service=iap.googleapis.com)
locals {
  iap_service_agent = "serviceAccount:service-${data.google_project.this.number}@gcp-sa-iap.iam.gserviceaccount.com"
}

resource "google_cloud_run_v2_service_iam_member" "iap_invokes_web" {
  count = local.lb_count

  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.web[0].name
  role     = "roles/run.invoker"
  member   = local.iap_service_agent
}

resource "google_cloud_run_v2_service_iam_member" "iap_invokes_api" {
  count = local.lb_count

  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_service.api[0].name
  role     = "roles/run.invoker"
  member   = local.iap_service_agent
}

# URL map: /api/* and the monitor WebSocket go to api, everything else to web.
resource "google_compute_url_map" "lb" {
  count = local.lb_count

  name            = "${var.prefix}-lb"
  project         = var.project_id
  default_service = google_compute_backend_service.web[0].id

  host_rule {
    hosts        = [var.lb_domain]
    path_matcher = "main"
  }

  path_matcher {
    name            = "main"
    default_service = google_compute_backend_service.web[0].id

    path_rule {
      paths   = ["/api", "/api/*", "/ws", "/ws/*"]
      service = google_compute_backend_service.api[0].id
    }
  }
}

resource "google_compute_managed_ssl_certificate" "lb" {
  count = local.lb_count

  name    = "${var.prefix}-lb-cert"
  project = var.project_id

  managed {
    domains = [var.lb_domain]
  }
}

resource "google_compute_target_https_proxy" "lb" {
  count = local.lb_count

  name             = "${var.prefix}-lb-proxy"
  project          = var.project_id
  url_map          = google_compute_url_map.lb[0].id
  ssl_certificates = [google_compute_managed_ssl_certificate.lb[0].id]
}

resource "google_compute_global_address" "lb" {
  count = local.lb_count

  name    = "${var.prefix}-lb-ip"
  project = var.project_id
}

resource "google_compute_global_forwarding_rule" "lb" {
  count = local.lb_count

  name                  = "${var.prefix}-lb-https"
  project               = var.project_id
  load_balancing_scheme = "EXTERNAL_MANAGED"
  ip_address            = google_compute_global_address.lb[0].id
  port_range            = "443"
  target                = google_compute_target_https_proxy.lb[0].id
}

output "lb_ip" {
  description = "External LB IP (point var.lb_domain's A record here). Null until enable_lb."
  value       = try(google_compute_global_address.lb[0].address, null)
}
