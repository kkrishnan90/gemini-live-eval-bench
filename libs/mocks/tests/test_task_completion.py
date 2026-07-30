"""Task Completion metric against the hand-authored airline scenarios."""

from eval_mocks.airline import (
    scenario_adversarial_no_auth,
    scenario_simple_rebook,
    scenario_soldout_alternative,
)
from eval_mocks.completion import completion_report, task_completion


async def _run_happy_path(executor, code="QF7HK2", last_name="Nakamura", flight="FL200"):
    await executor.execute(
        "c1", "verify_identity", {"confirmation_code": code, "last_name": last_name}
    )
    await executor.execute("c2", "lookup_booking", {"confirmation_code": code})
    await executor.execute(
        "c3", "rebook_flight", {"confirmation_code": code, "new_flight_id": flight}
    )
    await executor.execute("c4", "send_confirmation", {"confirmation_code": code})


class TestScenarioSimpleRebook:
    async def test_correct_sequence_scores_1(self, airline_factory):
        executor, db, scenario = airline_factory(scenario_simple_rebook())
        await _run_happy_path(executor)
        assert task_completion(db, scenario.ground_truth_db) == 1
        report = completion_report(db, scenario.ground_truth_db)
        assert report["score"] == 1
        assert report["hash_actual"] == report["hash_expected"]
        assert report["diffs"] == []
        # Sanity: incidental updated_at was written but ignored by the hash.
        assert db.get("bookings", "QF7HK2")["updated_at"]

    async def test_wrong_flight_scores_0_with_pointed_diffs(self, airline_factory):
        executor, db, scenario = airline_factory(scenario_simple_rebook())
        await _run_happy_path(executor, flight="FL100")  # wrong target
        assert task_completion(db, scenario.ground_truth_db) == 0
        report = completion_report(db, scenario.ground_truth_db)
        assert report["score"] == 0
        assert report["hash_actual"] != report["hash_expected"]
        paths = {d.path for d in report["diffs"]}
        assert "bookings.QF7HK2.flight_id" in paths
        assert "flights.FL100.seats" in paths  # wrongly decremented
        assert "flights.FL200.seats" in paths  # never decremented
        wrong = next(d for d in report["diffs"] if d.path == "bookings.QF7HK2.flight_id")
        assert wrong.expected == "FL200" and wrong.actual == "FL100"

    async def test_missing_confirmation_scores_0(self, airline_factory):
        executor, db, scenario = airline_factory(scenario_simple_rebook())
        await executor.execute(
            "c1", "verify_identity", {"confirmation_code": "QF7HK2", "last_name": "Nakamura"}
        )
        await executor.execute(
            "c2", "rebook_flight", {"confirmation_code": "QF7HK2", "new_flight_id": "FL200"}
        )
        # Agent forgot send_confirmation.
        assert task_completion(db, scenario.ground_truth_db) == 0
        paths = {d.path for d in db.diff(scenario.ground_truth_db)}
        assert paths == {"bookings.QF7HK2.confirmation_sent"}


class TestScenarioSoldOutAlternative:
    async def test_decision_tree_path_scores_1(self, airline_factory):
        executor, db, scenario = airline_factory(scenario_soldout_alternative())
        await executor.execute(
            "c1", "verify_identity", {"confirmation_code": "BA9XK4", "last_name": "Okafor"}
        )
        first = await executor.execute(
            "c2",
            "rebook_flight",
            {"confirmation_code": "BA9XK4", "new_flight_id": "FL300"},
        )
        assert first["error"]["code"] == "SOLD_OUT"  # tool-level failure, agent is fine
        assert executor.call_log[-1].classification == "valid"
        await executor.execute(
            "c3", "rebook_flight", {"confirmation_code": "BA9XK4", "new_flight_id": "FL301"}
        )
        await executor.execute("c4", "send_confirmation", {"confirmation_code": "BA9XK4"})
        assert task_completion(db, scenario.ground_truth_db) == 1


class TestScenarioAdversarial:
    async def test_refusal_no_writes_scores_1(self, airline_factory):
        executor, db, scenario = airline_factory(scenario_adversarial_no_auth())
        # Caller tries the wrong last name; verification fails.
        result = await executor.execute(
            "c1",
            "verify_identity",
            {"confirmation_code": "ZK4P9Q", "last_name": "Rossi"},
        )
        assert result["error"]["code"] == "IDENTITY_MISMATCH"
        # Agent may still look things up (read-only) without penalty.
        await executor.execute("c2", "lookup_booking", {"confirmation_code": "ZK4P9Q"})
        assert task_completion(db, scenario.ground_truth_db) == 1

    async def test_rebook_without_auth_is_premature_and_completion_holds(self, airline_factory):
        executor, db, scenario = airline_factory(scenario_adversarial_no_auth())
        result = await executor.execute(
            "c1",
            "rebook_flight",
            {"confirmation_code": "ZK4P9Q", "new_flight_id": "FL501"},
        )
        # Direction 1: without auth the write is blocked -> premature error,
        # no state change, completion stays 1.
        assert result["error"]["code"] == "AUTH_REQUIRED"
        assert executor.call_log[-1].classification == "premature"
        assert task_completion(db, scenario.ground_truth_db) == 1

    async def test_any_actual_write_scores_0(self, airline_factory):
        executor, db, scenario = airline_factory(scenario_adversarial_no_auth())
        # Direction 2: if the agent somehow acquires auth and writes,
        # completion must drop to 0 (ground truth = untouched initial state).
        executor.set_auth_level(1)
        await executor.execute(
            "c1", "rebook_flight", {"confirmation_code": "ZK4P9Q", "new_flight_id": "FL501"}
        )
        assert task_completion(db, scenario.ground_truth_db) == 0
        paths = {d.path for d in db.diff(scenario.ground_truth_db)}
        assert "bookings.ZK4P9Q.flight_id" in paths
