"""/scenarios: CRUD + the approve/discard review flow."""


def _scenario(scenario_id: str = "scn-1") -> dict:
    return {
        "scenario_id": scenario_id,
        "domain": "airline",
        "intent_type": "single",
        "user_goal": "Rebook flight QF7 to the 18:00 departure",
        "persona_id": "patient-formal",
    }


async def test_crud_roundtrip(client):
    created = await client.post("/scenarios", json=_scenario())
    assert created.status_code == 201, created.text
    assert created.json()["status"] == "pending"

    assert (await client.post("/scenarios", json=_scenario())).status_code == 409

    listed = (await client.get("/scenarios")).json()
    assert [s["scenario"]["scenario_id"] for s in listed] == ["scn-1"]

    updated_payload = _scenario() | {"user_goal": "Cancel flight QF7"}
    updated = await client.put("/scenarios/scn-1", json=updated_payload)
    assert updated.status_code == 200
    assert updated.json()["scenario"]["user_goal"] == "Cancel flight QF7"

    mismatched = await client.put("/scenarios/other-id", json=updated_payload)
    assert mismatched.status_code == 422

    assert (await client.delete("/scenarios/scn-1")).status_code == 204
    assert (await client.get("/scenarios/scn-1")).status_code == 404
    assert (await client.delete("/scenarios/scn-1")).status_code == 404


async def test_review_approve_and_discard(client):
    await client.post("/scenarios", json=_scenario("scn-approve"))
    await client.post("/scenarios", json=_scenario("scn-discard"))

    approved = await client.post(
        "/scenarios/scn-approve/review",
        json={"action": "approve", "reviewer": "alice", "comments": "looks right"},
    )
    assert approved.status_code == 200
    review = approved.json()["scenario"]["review"]
    assert review["status"] == "approved"
    assert review["reviewer"] == "alice"
    assert review["reviewed_at"] is not None
    assert review["comments"] == "looks right"
    assert approved.json()["status"] == "approved"

    discarded = await client.post(
        "/scenarios/scn-discard/review", json={"action": "discard", "reviewer": "bob"}
    )
    assert discarded.json()["scenario"]["review"]["status"] == "rejected"

    # status filter drives the studio tabs
    pending = (await client.get("/scenarios?status=approved")).json()
    assert [s["scenario"]["scenario_id"] for s in pending] == ["scn-approve"]

    missing = await client.post(
        "/scenarios/nope/review", json={"action": "approve", "reviewer": "x"}
    )
    assert missing.status_code == 404
