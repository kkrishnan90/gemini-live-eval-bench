from __future__ import annotations

import copy

import pytest
from eval_evidence import evidence_instrument_series_key
from eval_schemas import SimulatorConfig

from scripts.release_record import (
    COMPONENTS,
    ReleaseRecordError,
    build_approval_boundary,
    build_candidate,
    finalize_record,
    parse_component_refs,
    terraform_variables,
)


def _component_values(digest_char: str = "a") -> list[str]:
    return [
        f"{name}=registry.example/bench/{name}@sha256:{digest_char * 64}" for name in COMPONENTS
    ]


def _candidate():
    return build_candidate(
        release_id="github-123-1",
        source_commit="b" * 40,
        source_ref="refs/tags/v1.2.3",
        repository="org/repo",
        build_id="123",
        build_attempt=1,
        build_url="https://example.invalid/run/123",
        components=parse_component_refs(_component_values()),
        compatibility={"schema_version": 1},
        protected_environment_enforced=True,
        created_at="2026-08-23T00:00:00Z",
    )


def test_candidate_binds_one_source_and_exact_component_digests():
    record = _candidate()

    assert record["state"] == "candidate_unqualified"
    assert record["source"]["commit"] == "b" * 40
    assert record["source"]["dirty"] is False
    assert record["qualification"]["release_pass"] is False
    assert set(record["components"]) == set(COMPONENTS)
    assert record["release_process"]["approval_boundary"] == {
        "protected_environment_enforced": True,
        "automated_gates_waived": False,
    }
    assert set(terraform_variables(record)["image_digests"].values()) == {f"sha256:{'a' * 64}"}


@pytest.mark.parametrize(
    "values, message",
    [
        (_component_values()[:-1], "missing components"),
        (_component_values() + [_component_values()[0]], "duplicate component"),
        (
            [*_component_values()[:-1], "web=registry.example/web:latest"],
            "image must end",
        ),
    ],
)
def test_component_parser_rejects_incomplete_mutable_or_duplicate_inputs(values, message):
    with pytest.raises(ReleaseRecordError, match=message):
        parse_component_refs(values)


def test_finalize_requires_exact_successful_deployment_verification():
    candidate = _candidate()
    verification = {
        "components": {
            name: {
                "digest": candidate["components"][name]["digest"],
                "matched": True,
            }
            for name in COMPONENTS
        },
        "all_matched": True,
    }

    final = finalize_record(
        candidate,
        verification,
        bootstrap_without_previous_record=True,
        verified_at="2026-08-23T00:01:00Z",
    )

    assert final["state"] == "deployed_verified"
    assert final["previous_release"] is None
    assert final["release_process"]["bootstrap_without_previous_record"] is True
    assert (
        final["release_process"]["approval_boundary"]
        == candidate["release_process"]["approval_boundary"]
    )
    assert final["qualification"]["release_pass"] is False


def test_finalize_rejects_even_one_digest_mismatch():
    candidate = _candidate()
    verification = {
        "components": {
            name: {
                "digest": candidate["components"][name]["digest"],
                "matched": True,
            }
            for name in COMPONENTS
        }
    }
    verification["components"]["web"]["matched"] = False

    with pytest.raises(ReleaseRecordError, match="web"):
        finalize_record(candidate, verification, bootstrap_without_previous_record=True)


def test_final_record_carries_previous_known_good_digests_for_rollback():
    candidate = _candidate()
    previous = copy.deepcopy(candidate)
    previous["release_id"] = "github-122-1"
    previous["state"] = "deployed_verified"
    verification = {
        "components": {
            name: {
                "digest": candidate["components"][name]["digest"],
                "matched": True,
            }
            for name in COMPONENTS
        }
    }

    final = finalize_record(candidate, verification, previous=previous)

    assert final["previous_release"]["release_id"] == "github-122-1"
    assert final["previous_release"]["components"] == previous["components"]
    assert final["release_process"]["bootstrap_without_previous_record"] is False


def test_finalize_refuses_silent_missing_previous_release():
    candidate = _candidate()
    verification = {
        "components": {
            name: {
                "digest": candidate["components"][name]["digest"],
                "matched": True,
            }
            for name in COMPONENTS
        }
    }

    with pytest.raises(ReleaseRecordError, match="explicit bootstrap provenance"):
        finalize_record(candidate, verification)


def test_one_release_waiver_is_complete_and_preserved_through_finalize():
    candidate = build_candidate(
        release_id="github-124-1",
        source_commit="c" * 40,
        source_ref="refs/heads/main",
        repository="org/repo",
        build_id="124",
        build_attempt=1,
        build_url="https://example.invalid/run/124",
        components=parse_component_refs(_component_values()),
        compatibility={"schema_version": 1},
        protected_environment_enforced=False,
        unprotected_environment_waiver=True,
        waiver_reason="private plan lacks protection",
        approval_actor="release-owner",
        approved_at="2026-08-24T01:02:03Z",
    )
    verification = {
        "components": {
            name: {"digest": candidate["components"][name]["digest"], "matched": True}
            for name in COMPONENTS
        }
    }

    final = finalize_record(candidate, verification, bootstrap_without_previous_record=True)

    boundary = final["release_process"]["approval_boundary"]
    assert boundary["protected_environment_enforced"] is False
    assert boundary["automated_gates_waived"] is False
    assert boundary["waiver"] == {
        "user_approved": True,
        "approved_by": "release-owner",
        "approved_at": "2026-08-24T01:02:03Z",
        "scope": "one_release_only",
        "reason": "private plan lacks protection",
        "next_release_requires_new_approval_or_protection": True,
    }
    assert final["release_process"]["bootstrap_without_previous_record"] is True


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (
            {
                "protected_environment_enforced": False,
                "unprotected_environment_waiver": False,
            },
            "explicit one-release waiver",
        ),
        (
            {"protected_environment_enforced": True, "unprotected_environment_waiver": True},
            "claims conflict",
        ),
        (
            {
                "protected_environment_enforced": False,
                "unprotected_environment_waiver": True,
            },
            "dispatching GitHub actor",
        ),
        (
            {
                "protected_environment_enforced": False,
                "unprotected_environment_waiver": True,
                "approval_actor": "actor",
                "waiver_reason": "reason",
                "approved_at": "not-utc",
            },
            "UTC ISO-8601",
        ),
    ],
)
def test_approval_boundary_rejects_incoherent_or_incomplete_claims(kwargs, message):
    with pytest.raises(ReleaseRecordError, match=message):
        build_approval_boundary(**kwargs)


def test_release_approval_provenance_is_excluded_from_instrument_series_identity():
    protected = _candidate()
    waived = copy.deepcopy(protected)
    waived["release_process"]["approval_boundary"] = build_approval_boundary(
        protected_environment_enforced=False,
        unprotected_environment_waiver=True,
        waiver_reason="one release",
        approval_actor="release-owner",
        approved_at="2026-08-24T01:02:03Z",
    )
    config = SimulatorConfig()

    assert protected["compatibility"] == waived["compatibility"]
    assert "approval_boundary" not in protected["compatibility"]
    assert evidence_instrument_series_key("a" * 64, config) == evidence_instrument_series_key(
        "a" * 64, config
    )
