terraform {
  backend "gcs" {
    bucket = "gemini-live-eval-tfstate-account-pocs"
    prefix = "live-eval-bench"
  }
}
