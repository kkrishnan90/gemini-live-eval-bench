"""Production plumbing for the scenario-generation kickoff (§14 wizard flow).

Two factory functions, both returning plain callables so tests can inject
fakes through ``create_app(job_trigger=…, contract_uploader=…)``:

- :func:`gcs_contract_uploader` — writes the submitted §4.3 contract to
  ``gs://$ARTIFACTS_BUCKET/generations/{job_id}/contract.json``.
- :func:`cloud_run_job_trigger` — executes the ``…-scenario-gen`` Cloud Run
  Job with per-execution container env overrides (GEN_JOB_ID,
  GEN_CONTRACT_GCS, GEN_N_SINGLE, GEN_N_MULTI, GEN_N_ADVERSARIAL).

google-cloud-* imports are deferred into the closures: the API only pays
for them on a real kickoff, and unit tests never import them.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

__all__ = ["cloud_run_job_trigger", "contract_object_name", "gcs_contract_uploader"]


def contract_object_name(job_id: str) -> str:
    """Bucket-relative object path for one generation job's contract."""
    return f"generations/{job_id}/contract.json"


def gcs_contract_uploader(bucket: str) -> Callable[[str, dict[str, Any]], str]:
    """Return ``upload(job_id, contract) -> gs:// uri`` targeting ``bucket``."""

    def upload(job_id: str, contract: dict[str, Any]) -> str:
        from google.cloud import storage  # deferred: kickoff-path only

        client = storage.Client()
        name = contract_object_name(job_id)
        blob = client.bucket(bucket).blob(name)
        blob.upload_from_string(json.dumps(contract, indent=2), content_type="application/json")
        return f"gs://{bucket}/{name}"

    return upload


def cloud_run_job_trigger(job_name: str) -> Callable[[dict[str, str]], None]:
    """Return ``trigger(env)`` running the Cloud Run Job ``job_name``
    (``projects/…/locations/…/jobs/…``) with container env overrides.

    Fire-and-forget: the returned callable does NOT wait for the execution
    LRO — job completion is reported through the ``generation_jobs`` row the
    job itself updates (scenario_gen.dbsink).
    """

    def trigger(env: dict[str, str]) -> None:
        from google.cloud import run_v2  # deferred: kickoff-path only

        overrides = run_v2.RunJobRequest.Overrides(
            container_overrides=[
                run_v2.RunJobRequest.Overrides.ContainerOverride(
                    env=[run_v2.EnvVar(name=k, value=v) for k, v in env.items()]
                )
            ]
        )
        run_v2.JobsClient().run_job(
            request=run_v2.RunJobRequest(name=job_name, overrides=overrides)
        )

    return trigger
