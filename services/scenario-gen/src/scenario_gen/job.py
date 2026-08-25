"""Cloud Run Job entry point: ``python -m scenario_gen.job``.

Executed by the API's ``POST /scenarios/generate`` via ``JobsClient.run_job``
with per-execution container env overrides:

- ``GEN_JOB_ID`` (required) — the ``generation_jobs`` row to report into.
- ``GEN_CONTRACT_GCS`` (required) — ``gs://…/generations/{id}/contract.json``.
- ``GEN_N_SINGLE`` / ``GEN_N_MULTI`` / ``GEN_N_ADVERSARIAL`` — pool sizes
  (defaults 3/0/0, matching the API request model).

Plus the job's baked-in env (terraform, infra/cloudrun.tf): ``DATABASE_URL``
+ ``DB_PASSWORD`` (Cloud SQL through the connector socket) and
``GOOGLE_CLOUD_PROJECT``. Text-generation clients resolve on the GLOBAL
Vertex endpoint (findings.md #9c).

Flow: download contract → validate (§4.3 intake) → ``pipeline.generate_pool``
→ insert every pooled scenario into the shared ``scenarios`` table
(:mod:`scenario_gen.dbsink`, raw SQL — schema owned by api.db_ext) → set the
``generation_jobs`` row to ``done`` with the ``PoolReport`` counts, or
``failed`` with the error string. The final status write happens in a
``finally`` so a crash can never leave the row stuck in ``running``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from typing import Any

from .dbsink import DbSink
from .intake import validate_input_contract
from .models import GenConfig, PoolReport
from .pipeline import GenClients, generate_pool

logger = logging.getLogger("scenario_gen.job")


def upload_report(gcs_contract_uri: str, report: PoolReport) -> None:
    """Persist the full PoolReport (incl. discard reasons) next to the
    contract, so 'generated N, pooled 0' outcomes are diagnosable."""
    try:
        bucket, _, obj = gcs_contract_uri[len("gs://") :].partition("/")
        report_obj = obj.rsplit("/", 1)[0] + "/pool_report.json"
        from google.cloud import storage

        storage.Client().bucket(bucket).blob(report_obj).upload_from_string(
            report.model_dump_json(indent=2), content_type="application/json"
        )
    except Exception:  # noqa: BLE001 — diagnostics only, never fail the job
        logger.exception("pool report upload failed")


__all__ = ["download_contract", "execute", "main"]

DEFAULT_DATABASE_URL = "postgresql+asyncpg://eval:eval@localhost:5432/eval"


def download_contract(gcs_uri: str) -> dict[str, Any]:
    """Fetch and parse the contract JSON from ``gs://bucket/object``."""
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"GEN_CONTRACT_GCS must be a gs:// uri, got {gcs_uri!r}")
    bucket, _, obj = gcs_uri[len("gs://") :].partition("/")
    from google.cloud import storage  # deferred: unit tests inject the contract

    raw = storage.Client().bucket(bucket).blob(obj).download_as_bytes()
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"contract at {gcs_uri} is not a JSON object")
    return parsed


def _make_client() -> Any:
    from google import genai

    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "account-pocs")
    return genai.Client(vertexai=True, project=project, location="global")


async def execute(
    job_id: str,
    raw_contract: dict[str, Any],
    config: GenConfig,
    sink: DbSink,
    clients: GenClients,
    *,
    generate_pool_fn: Any = generate_pool,
) -> tuple[str, PoolReport | None]:
    """Run the pipeline for one job; returns ``(final_status, report)``.

    The ``generation_jobs`` transition to a terminal state is ALWAYS written
    (``finally``): done + counts on success, failed + error otherwise.
    """
    status: str = "failed"
    counts: dict[str, Any] | None = None
    error: str | None = None
    report: PoolReport | None = None
    try:
        await sink.set_job_status(job_id, "running")
        use_case = validate_input_contract(raw_contract)
        pool: list[Any] = []
        report = await generate_pool_fn(
            clients, use_case, config, scenario_sink=pool.append, report_sink=None
        )
        if os.environ.get("GEN_CONTRACT_GCS", "").startswith("gs://"):
            upload_report(os.environ["GEN_CONTRACT_GCS"], report)
        expected = config.n_single + config.n_multi + config.n_adversarial
        counts = {
            **report.counts.model_dump(),
            "inserted": 0,
            "skipped_existing": 0,
            "expected": expected,
        }
        if report.discards:
            counts["discard_reasons"] = [
                {"scenario_id": d.scenario_id, "reason": d.reason[:500]} for d in report.discards
            ]
        if not pool:
            raise RuntimeError(
                "incomplete scenario pool: "
                f"expected {expected}, generated 0, "
                f"discarded {report.counts.discarded}"
            )
        inserted = skipped = 0
        for scenario in pool:
            if await sink.insert_scenario(scenario):
                inserted += 1
            else:
                skipped += 1
                logger.warning(
                    "scenario %s already exists — skipped (existing row wins)",
                    scenario.scenario_id,
                )
        status = "done"
        counts["inserted"] = inserted
        counts["skipped_existing"] = skipped
        for d in report.discards:
            logger.warning("discard: %s", d.model_dump())
    except Exception as exc:  # noqa: BLE001 — everything lands on the job row
        error = f"{type(exc).__name__}: {exc}"
        logger.exception("job %s pipeline failed", job_id)
    finally:
        await sink.set_job_status(job_id, status, counts=counts, error=error)
    return status, report


def main() -> int:
    job_id = os.environ.get("GEN_JOB_ID", "")
    contract_uri = os.environ.get("GEN_CONTRACT_GCS", "")
    if not job_id or not contract_uri:
        print("GEN_JOB_ID and GEN_CONTRACT_GCS are required", file=sys.stderr)
        return 2

    config = GenConfig(
        n_single=int(os.environ.get("GEN_N_SINGLE", "3")),
        n_multi=int(os.environ.get("GEN_N_MULTI", "0")),
        n_adversarial=int(os.environ.get("GEN_N_ADVERSARIAL", "0")),
    )
    sink = DbSink.from_url(
        os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL),
        os.environ.get("DB_PASSWORD"),
    )
    raw_contract = download_contract(contract_uri)
    client = _make_client()
    clients = GenClients(brain=client)

    async def _run() -> str:
        try:
            status, report = await execute(job_id, raw_contract, config, sink, clients)
        finally:
            await sink.dispose()
        if report is not None:
            print(
                f"job {job_id}: {status}; scenarios={len(report.scenario_ids)} "
                f"counts={report.counts.model_dump()}"
            )
        else:
            print(f"job {job_id}: {status}", file=sys.stderr)
        return status

    return 0 if asyncio.run(_run()) == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
