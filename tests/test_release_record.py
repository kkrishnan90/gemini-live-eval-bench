from __future__ import annotations

import copy

import pytest

from scripts.release_record import (
    COMPONENTS,
    ReleaseRecordError,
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
        created_at="2026-08-23T00:00:00Z",
    )


def test_candidate_binds_one_source_and_exact_component_digests():
    record = _candidate()

    assert record["state"] == "candidate_unqualified"
    assert record["source"]["commit"] == "b" * 40
    assert record["source"]["dirty"] is False
    assert record["qualification"]["release_pass"] is False
    assert set(record["components"]) == set(COMPONENTS)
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
