# Cloud SQL Postgres: scenarios, runs, trials, scores, judge rationales.
#
# Phase 0 keeps networking simple: public IP with an EMPTY authorized-networks
# list (nothing can connect directly; services use the Cloud SQL connector /
# Auth Proxy via roles/cloudsql.client). This lets the first apply succeed
# without VPC plumbing. To move to private IP later, set
# ip_configuration.ipv4_enabled = false and supply private_network.

resource "google_sql_database_instance" "pg" {
  name             = "${var.prefix}-pg"
  project          = var.project_id
  region           = var.region
  database_version = "POSTGRES_16"

  deletion_protection = true

  settings {
    # Right-sized for the bench (2 vCPU / 8 GB). For a cheap dev sandbox use:
    # tier = "db-f1-micro"
    tier      = "db-custom-2-8192"
    edition   = "ENTERPRISE"
    disk_type = "PD_SSD"
    disk_size = 20

    ip_configuration {
      ipv4_enabled = true
      # Intentionally no authorized_networks: direct public connections are
      # impossible; use the Cloud SQL connector (IAM-authorized) instead.
    }

    backup_configuration {
      enabled                        = true
      point_in_time_recovery_enabled = true
    }
  }

  depends_on = [google_project_service.services]
}

resource "google_sql_database" "evalbench" {
  name     = "evalbench"
  project  = var.project_id
  instance = google_sql_database_instance.pg.name
}

resource "random_password" "db" {
  length  = 32
  special = false
}

resource "google_sql_user" "evalbench" {
  name     = "evalbench"
  project  = var.project_id
  instance = google_sql_database_instance.pg.name
  password = random_password.db.result
}

resource "google_secret_manager_secret" "db_password" {
  secret_id = "${var.prefix}-db-password"
  project   = var.project_id

  replication {
    auto {}
  }

  depends_on = [google_project_service.services]
}

resource "google_secret_manager_secret_version" "db_password" {
  secret      = google_secret_manager_secret.db_password.id
  secret_data = random_password.db.result
}
