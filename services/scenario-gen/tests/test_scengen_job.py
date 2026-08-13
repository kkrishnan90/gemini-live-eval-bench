"""scenario_gen.job — Cloud Run Job entry unit tests (all fakes, no network).

The DB sink and the pipeline are injected: these tests pin the job's
control flow (running → done|failed, ALWAYS via finally) and the env-driven
entry contract; the real-SQL sink is proven against the api schema in
services/api/tests/test_generation_dbsink.py.
"""

from __future__ import annotations

from typing import Any

import pytest
from conftest import make_single_scenario, telco_contract
from scenario_gen.job import download_contract, execute, main
from scenario_gen.models import GenConfig, PoolReport
from scenario_gen.pipeline import GenClients


class FakeSink:
    """Records set_job_status transitions and inserted scenarios."""

    def __init__(self, fail_on_insert: bool = False) -> None:
        self.status_calls: list[dict[str, Any]] = []
        self.scenarios: list[Any] = []
        self.fail_on_insert = fail_on_insert

    async def set_job_status(self, job_id, status, *, counts=None, error=None):
        self.status_calls.append(
            {"job_id": job_id, "status": status, "counts": counts, "error": error}
        )

    async def insert_scenario(self, scenario):
        if self.fail_on_insert:
            raise RuntimeError("db unreachable")
        self.scenarios.append(scenario)
        return True


def make_report(**counts: int) -> PoolReport:
    report = PoolReport(use_case="Telco support")
    for k, v in counts.items():
        setattr(report.counts, k, v)
    return report


async def test_execute_success_inserts_scenarios_and_reports_counts():
    scenarios = [make_single_scenario("AC001"), make_single_scenario("AC002")]

    async def fake_generate_pool(clients, use_case, config, *, scenario_sink, report_sink):
        assert use_case.use_case.name == "Telco support"
        assert (config.n_single, config.n_multi, config.n_adversarial) == (2, 0, 0)
        for s in scenarios:
            scenario_sink(s)
        report = make_report(generated=2, passed_consistency=2, discarded=0, stress_passed=2)
        report.scenario_ids = [s.scenario_id for s in scenarios]
        return report

    sink = FakeSink()
    status, report = await execute(
        "job-ok",
        telco_contract(),
        GenConfig(n_single=2, n_multi=0, n_adversarial=0),
        sink,
        GenClients(brain=object()),
        generate_pool_fn=fake_generate_pool,
    )

    assert status == "done"
    assert sink.scenarios == scenarios
    assert [c["status"] for c in sink.status_calls] == ["running", "done"]
    final = sink.status_calls[-1]
    assert final["job_id"] == "job-ok"
    assert final["status"] == "done"
    assert final["error"] is None
    counts = final["counts"]
    assert counts["generated"] == 2
    assert counts["passed_consistency"] == 2
    assert counts["discarded"] == 0
    assert counts["stress_passed"] == 2
    assert counts["inserted"] == 2
    assert counts["skipped_existing"] == 0
    assert counts["expected"] == 2
    # No discards → no discard_reasons key
    assert "discard_reasons" not in counts
    assert report is not None and len(report.scenario_ids) == 2


async def test_execute_invalid_contract_fails_with_intake_errors():
    async def must_not_run(*a, **kw):  # pragma: no cover - guarded by assertion
        raise AssertionError("pipeline must not run on an invalid contract")

    sink = FakeSink()
    status, report = await execute(
        "job-bad",
        {"nope": True},
        GenConfig(n_single=1, n_multi=0, n_adversarial=0),
        sink,
        GenClients(brain=object()),
        generate_pool_fn=must_not_run,
    )
    assert status == "failed" and report is None
    final = sink.status_calls[-1]
    assert final["status"] == "failed"
    assert "use_case" in final["error"]  # the friendly intake error list
    assert final["counts"] is None


async def test_execute_pipeline_crash_always_writes_failed_in_finally():
    async def exploding_pool(*a, **kw):
        raise RuntimeError("stage 3 blew up")

    sink = FakeSink()
    status, _ = await execute(
        "job-crash",
        telco_contract(),
        GenConfig(),
        sink,
        GenClients(brain=object()),
        generate_pool_fn=exploding_pool,
    )
    assert status == "failed"
    assert [c["status"] for c in sink.status_calls] == ["running", "failed"]
    assert sink.status_calls[-1]["error"] == "RuntimeError: stage 3 blew up"


async def test_execute_insert_failure_marks_failed_not_done():
    async def fake_generate_pool(clients, use_case, config, *, scenario_sink, report_sink):
        scenario_sink(make_single_scenario("AC001"))
        return make_report(generated=1, passed_consistency=1)

    sink = FakeSink(fail_on_insert=True)
    status, _ = await execute(
        "job-db",
        telco_contract(),
        GenConfig(n_single=1, n_multi=0, n_adversarial=0),
        sink,
        GenClients(brain=object()),
        generate_pool_fn=fake_generate_pool,
    )
    assert status == "failed"
    assert sink.status_calls[-1]["status"] == "failed"
    assert "db unreachable" in sink.status_calls[-1]["error"]


async def test_execute_partial_pool_inserts_and_sets_done():
    """Non-empty pool smaller than expected → done with inserted scenarios + discard_reasons."""
    from scenario_gen.models import Discard

    good = make_single_scenario("AC001")

    async def fake_generate_pool(clients, use_case, config, *, scenario_sink, report_sink):
        scenario_sink(good)
        report = make_report(generated=4, passed_consistency=1, discarded=1, stress_passed=1)
        report.discards.append(
            Discard(scenario_id="workflow-slot-1", reason="consistency violations: entity missing")
        )
        report.scenario_ids = [good.scenario_id]
        return report

    sink = FakeSink()
    status, rpt = await execute(
        "job-partial",
        telco_contract(),
        GenConfig(n_single=2, n_multi=0, n_adversarial=0),
        sink,
        GenClients(brain=object()),
        generate_pool_fn=fake_generate_pool,
    )

    # Partial pool → done (not failed), scenarios inserted.
    assert status == "done"
    assert sink.scenarios == [good]
    assert [c["status"] for c in sink.status_calls] == ["running", "done"]
    counts = sink.status_calls[-1]["counts"]
    assert counts["inserted"] == 1
    assert counts["expected"] == 2
    assert counts["discard_reasons"] == [
        {"scenario_id": "workflow-slot-1", "reason": "consistency violations: entity missing"}
    ]
    assert sink.status_calls[-1]["error"] is None


async def test_execute_empty_pool_fails_with_error():
    """Empty pool (all slots discarded) → failed, nothing inserted."""

    async def fake_generate_pool(clients, use_case, config, *, scenario_sink, report_sink):
        # No scenarios added to pool — all discarded.
        return make_report(generated=4, passed_consistency=0, discarded=2)

    sink = FakeSink()
    status, _ = await execute(
        "job-empty",
        telco_contract(),
        GenConfig(n_single=2, n_multi=0, n_adversarial=0),
        sink,
        GenClients(brain=object()),
        generate_pool_fn=fake_generate_pool,
    )

    assert status == "failed"
    assert sink.scenarios == []
    assert "incomplete scenario pool: expected 2, generated 0" in sink.status_calls[-1]["error"]


def test_main_requires_job_env(monkeypatch):
    monkeypatch.delenv("GEN_JOB_ID", raising=False)
    monkeypatch.delenv("GEN_CONTRACT_GCS", raising=False)
    assert main() == 2


def test_download_contract_rejects_non_gcs_uri():
    with pytest.raises(ValueError, match="gs://"):
        download_contract("http://example.com/contract.json")
