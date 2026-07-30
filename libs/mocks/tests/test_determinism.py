"""Determinism: the same script against fresh state yields identical artifacts."""

from eval_mocks.airline import scenario_simple_rebook, scenario_soldout_alternative
from eval_mocks.completion import completion_report

_SCRIPT_SIMPLE = [
    ("c1", "verify_identity", {"confirmation_code": "QF7HK2", "last_name": "Nakamura"}),
    ("c2", "lookup_booking", {"confirmation_code": "QF7HK2"}),
    ("c3", "rebook_flight", {"confirmation_code": "QF7HK2", "new_flight_id": "FL200"}),
    ("c4", "send_confirmation", {"confirmation_code": "QF7HK2"}),
]

_SCRIPT_SOLDOUT = [
    ("c1", "verify_identity", {"confirmation_code": "BA9XK4", "last_name": "Okafor"}),
    ("c2", "rebook_flight", {"confirmation_code": "BA9XK4", "new_flight_id": "FL300"}),
    ("c3", "rebook_flight", {"confirmation_code": "BA9XK4", "new_flight_id": "FL301"}),
    ("c4", "send_confirmation", {"confirmation_code": "BA9XK4"}),
]


async def _run(airline_factory, scenario, script):
    executor, db, scenario = airline_factory(scenario)
    results = [await executor.execute(tcid, name, args) for tcid, name, args in script]
    report = completion_report(db, scenario.ground_truth_db)
    return db.canonical_hash(), results, executor.validity_summary(), report


async def test_same_script_twice_identical_hashes(airline_factory):
    h1, r1, s1, rep1 = await _run(airline_factory, scenario_simple_rebook(), _SCRIPT_SIMPLE)
    h2, r2, s2, rep2 = await _run(airline_factory, scenario_simple_rebook(), _SCRIPT_SIMPLE)
    assert h1 == h2
    assert r1 == r2
    assert s1 == s2
    assert rep1["hash_actual"] == rep2["hash_actual"]
    assert rep1["hash_expected"] == rep2["hash_expected"]
    assert rep1["score"] == rep2["score"] == 1


async def test_soldout_script_deterministic(airline_factory):
    h1, r1, s1, rep1 = await _run(airline_factory, scenario_soldout_alternative(), _SCRIPT_SOLDOUT)
    h2, r2, s2, rep2 = await _run(airline_factory, scenario_soldout_alternative(), _SCRIPT_SOLDOUT)
    assert (h1, r1, s1, rep1["score"]) == (h2, r2, s2, rep2["score"])
    assert rep1["score"] == 1


async def test_trial_isolation(airline_factory):
    """Two concurrent trials of the same scenario never share state."""
    ex_a, db_a, _ = airline_factory(scenario_simple_rebook())
    ex_b, db_b, sc_b = airline_factory(scenario_simple_rebook())
    await ex_a.execute(
        "c1", "verify_identity", {"confirmation_code": "QF7HK2", "last_name": "Nakamura"}
    )
    await ex_a.execute(
        "c2", "rebook_flight", {"confirmation_code": "QF7HK2", "new_flight_id": "FL200"}
    )
    assert db_b.canonical_hash() == db_b.hash_of(sc_b.initial_db)
    assert ex_b.auth_level == 0
