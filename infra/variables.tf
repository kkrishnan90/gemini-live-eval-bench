variable "project_id" {
  description = "GCP project ID hosting the Live Eval Bench."
  type        = string
  default     = "account-pocs"
}

variable "region" {
  description = "Primary region for all regional resources (keep trial workers and the Live endpoint co-located)."
  type        = string
  default     = "us-central1"
}

variable "prefix" {
  description = "Name prefix carried by every named resource. Underscore variant (gemini_live_eval) is derived where dashes are illegal (BigQuery)."
  type        = string
  default     = "gemini-live-eval"
}

locals {
  # Underscore variant for resources that disallow dashes (BigQuery datasets).
  prefix_underscore = replace(var.prefix, "-", "_")
}

variable "allow_unauthenticated" {
  description = "POC/testing only: expose api+web on public run.app URLs with allUsers invoker. Superseded by enable_lb + IAP for production."
  type        = bool
  default     = false
}

variable "simulator_live_enabled" {
  description = "Enable the second Vertex Gemini Live session used by the native caller simulator."
  type        = bool
  default     = false
}

variable "orchestrator_max_instances" {
  description = "Maximum orchestrator instances. Aggregate Live-session ceiling is this value multiplied by GOVERNOR_LIVE_CAP (3)."
  type        = number
  default     = 1

  validation {
    condition     = var.orchestrator_max_instances >= 1 && floor(var.orchestrator_max_instances) == var.orchestrator_max_instances
    error_message = "orchestrator_max_instances must be a positive integer."
  }
}
