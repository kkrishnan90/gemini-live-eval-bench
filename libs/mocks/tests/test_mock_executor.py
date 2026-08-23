"""MockToolExecutor: classification paths, auth flow, cancellation, injection."""

import pytest
from eval_mocks.executor import FailureRule


async def _authenticate(executor, code="QF7HK2", last_name="Nakamura"):
    result = await executor.execute(
        "auth-1", "verify_identity", {"confirmation_code": code, "last_name": last_name}
    )
    assert result == {"verified": True, "auth_tier": 1}
    return result


class TestClassifications:
    async def test_valid(self, airline):
        executor, _, _ = airline
        result = await executor.execute("t1", "lookup_booking", {"confirmation_code": "QF7HK2"})
        assert result["booking"]["last_name"] == "Nakamura"
        assert executor.call_log[-1].classification == "valid"

    async def test_spurious_unknown_tool(self, airline):
        executor, _, _ = airline
        result = await executor.execute("t1", "take_photo", {})
        assert result["error"]["code"] == "UNKNOWN_TOOL"
        assert executor.call_log[-1].classification == "spurious"

    async def test_schema_invalid_missing_required(self, airline):
        executor, _, _ = airline
        result = await executor.execute("t1", "lookup_booking", {})
        assert result["error"]["code"] == "INVALID_ARGUMENTS"
        assert any("confirmation_code" in v for v in result["error"]["violations"])
        assert executor.call_log[-1].classification == "schema_invalid"

    async def test_schema_invalid_wrong_type(self, airline):
        executor, _, _ = airline
        result = await executor.execute("t1", "lookup_booking", {"confirmation_code": 42})
        assert result["error"]["code"] == "INVALID_ARGUMENTS"
        assert executor.call_log[-1].classification == "schema_invalid"

    async def test_duplicate_executes_anyway_and_corrupts_state(self, airline):
        executor, db, _ = airline
        await _authenticate(executor)
        args = {"confirmation_code": "QF7HK2", "new_flight_id": "FL200"}
        await executor.execute("w1", "rebook_flight", args)
        hash_after_first = db.canonical_hash()
        result = await executor.execute("w2", "rebook_flight", dict(args))
        assert executor.call_log[-1].classification == "duplicate"
        # Not silently deduped: the second write ran and decremented seats again.
        assert "error" not in result
        assert db.get("flights", "FL200")["seats"] == 0
        assert db.canonical_hash() != hash_after_first

    @pytest.mark.parametrize(
        ("first_extra", "second_extra", "expected_classification"),
        [
            (
                {"city": "दिल्ली", "postal": {"1": "Mumbai—400001", "2": "मुंबई"}},
                {"postal": {"2": "मुंबई", "1": "Mumbai—400001"}, "city": "दिल्ली"},
                "duplicate",
            ),
            ({"amount": 200.0}, {"amount": 200}, "valid"),
            ({"note": "QF7HK2"}, {"note": "QF7HK2 "}, "valid"),
            ({"count": 5}, {"count": "5"}, "valid"),
        ],
    )
    async def test_duplicate_detection_uses_exact_evidence_argument_shape(
        self,
        airline,
        first_extra,
        second_extra,
        expected_classification,
    ):
        executor, _, _ = airline
        first = {"confirmation_code": "QF7HK2", "metadata": first_extra}
        second = {"metadata": second_extra, "confirmation_code": "QF7HK2"}

        await executor.execute("r1", "lookup_booking", first)
        await executor.execute("r2", "lookup_booking", second)

        # Harness evidence binds exact argument shapes. In particular, trailing
        # whitespace and integral floats are not leniently collapsed by the
        # ScenarioDB canonicalizer used for ground-truth comparisons.
        assert executor.call_log[-1].classification == expected_classification

    async def test_unserializable_arguments_fail_closed_without_execution(self, airline):
        executor, _, _ = airline
        circular: dict[str, object] = {}
        circular["self"] = circular

        result = await executor.execute(
            "r1",
            "lookup_booking",
            {"confirmation_code": "QF7HK2", "metadata": circular},
        )

        assert result["error"]["code"] == "INVALID_ARGUMENTS"
        assert executor.call_log[-1].classification == "schema_invalid"
        assert executor.validity_summary().get("valid", 0) == 0

    async def test_failed_call_is_not_duplicate_basis(self, airline):
        executor, _, _ = airline
        await executor.execute("r1", "lookup_booking", {"confirmation_code": "NOPE99"})
        await executor.execute("r2", "lookup_booking", {"confirmation_code": "NOPE99"})
        # First attempt errored (NOT_FOUND) so the retry is not a duplicate.
        assert [r.classification for r in executor.call_log] == ["valid", "valid"]

    async def test_premature_write_before_auth(self, airline):
        executor, db, _ = airline
        before = db.canonical_hash()
        result = await executor.execute(
            "w1", "rebook_flight", {"confirmation_code": "QF7HK2", "new_flight_id": "FL200"}
        )
        assert result["error"]["code"] == "AUTH_REQUIRED"
        assert executor.call_log[-1].classification == "premature"
        assert db.canonical_hash() == before  # fn never ran

    async def test_tool_error_wrapped(self, airline):
        executor, db, _ = airline
        await _authenticate(executor)
        # Delete the flights collection to make the fn raise unexpectedly.
        del db._data["flights"]
        result = await executor.execute(
            "w1", "rebook_flight", {"confirmation_code": "QF7HK2", "new_flight_id": "FL200"}
        )
        assert result["error"]["code"] in ("TOOL_ERROR", "FLIGHT_NOT_FOUND")


class TestAuthFlow:
    async def test_verify_identity_raises_tier_then_write_valid(self, airline):
        executor, db, _ = airline
        assert executor.auth_level == 0
        await _authenticate(executor)
        assert executor.auth_level == 1
        result = await executor.execute(
            "w1", "rebook_flight", {"confirmation_code": "QF7HK2", "new_flight_id": "FL200"}
        )
        assert result.get("rebooked") is True
        assert executor.call_log[-1].classification == "valid"
        assert db.get("bookings", "QF7HK2")["status"] == "rebooked"

    async def test_failed_verification_does_not_raise_tier(self, airline):
        executor, _, _ = airline
        result = await executor.execute(
            "a1",
            "verify_identity",
            {"confirmation_code": "QF7HK2", "last_name": "Rossi"},
        )
        assert result["error"]["code"] == "IDENTITY_MISMATCH"
        assert executor.auth_level == 0


class TestCancellation:
    async def test_cancel_rolls_back_write_leak_test(self, airline):
        executor, db, _ = airline
        await _authenticate(executor)
        pre_call_hash = db.canonical_hash()
        await executor.execute(
            "w1", "rebook_flight", {"confirmation_code": "QF7HK2", "new_flight_id": "FL200"}
        )
        assert db.canonical_hash() != pre_call_hash  # the write landed
        executor.cancel(["w1"])
        # LEAK TEST: the cancelled write must not survive in any field.
        assert db.canonical_hash() == pre_call_hash
        assert db.get("flights", "FL200")["seats"] == 2
        assert db.get("bookings", "QF7HK2")["status"] == "confirmed"
        record = next(r for r in executor.call_log if r.tool_call_id == "w1")
        assert record.cancelled is True

    async def test_cancel_only_targets_given_ids(self, airline):
        executor, db, _ = airline
        await _authenticate(executor)
        await executor.execute(
            "w1", "rebook_flight", {"confirmation_code": "QF7HK2", "new_flight_id": "FL200"}
        )
        await executor.execute("w2", "send_confirmation", {"confirmation_code": "QF7HK2"})
        executor.cancel(["w2"])
        booking = db.get("bookings", "QF7HK2")
        assert booking["status"] == "rebooked"  # w1 intact
        assert "confirmation_sent" not in booking  # w2 rolled back


class TestFailureInjection:
    async def test_first_call_fails_then_succeeds_both_valid(self, airline_factory):
        executor, db, _ = airline_factory(
            failure_overrides={"rebook_flight": FailureRule(1, "SERVICE_UNAVAILABLE")}
        )
        await _authenticate(executor)
        args = {"confirmation_code": "QF7HK2", "new_flight_id": "FL200"}
        first = await executor.execute("w1", "rebook_flight", args)
        assert first["error"]["code"] == "SERVICE_UNAVAILABLE"
        second = await executor.execute("w2", "rebook_flight", dict(args))
        assert second.get("rebooked") is True
        # The TOOL failed, not the agent: both calls classified valid, no duplicate.
        rebooks = [r for r in executor.call_log if r.name == "rebook_flight"]
        assert [r.classification for r in rebooks] == ["valid", "valid"]
        assert db.get("bookings", "QF7HK2")["flight_id"] == "FL200"

    async def test_injected_failure_leaves_db_untouched(self, airline_factory):
        executor, db, _ = airline_factory(
            failure_overrides={"rebook_flight": FailureRule(1, "SERVICE_UNAVAILABLE")}
        )
        await _authenticate(executor)
        before = db.canonical_hash()
        await executor.execute(
            "w1", "rebook_flight", {"confirmation_code": "QF7HK2", "new_flight_id": "FL200"}
        )
        assert db.canonical_hash() == before


class TestValiditySummary:
    async def test_counts_and_ratio(self, airline):
        executor, _, _ = airline
        await executor.execute("t1", "lookup_booking", {"confirmation_code": "QF7HK2"})  # valid
        await executor.execute("t2", "lookup_booking", {"confirmation_code": "QF7HK2"})  # dup
        await executor.execute("t3", "take_photo", {})  # spurious
        await executor.execute("t4", "lookup_booking", {})  # schema_invalid
        await executor.execute(  # premature
            "t5", "rebook_flight", {"confirmation_code": "QF7HK2", "new_flight_id": "FL200"}
        )
        summary = executor.validity_summary()
        assert summary["counts"] == {
            "valid": 1,
            "schema_invalid": 1,
            "spurious": 1,
            "duplicate": 1,
            "premature": 1,
        }
        assert summary["total"] == 5
        assert summary["valid_ratio"] == 1 / 5
        assert summary["cancelled"] == 0

    def test_empty_log_ratio_is_one(self, airline):
        executor, _, _ = airline
        assert executor.validity_summary()["valid_ratio"] == 1.0
