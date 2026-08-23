"""/scenarios: CRUD + the approve/discard review flow."""

from api_fixtures import typed_speech_scenario_payload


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


async def test_typed_scenario_approval_is_fail_closed_and_actionable(client):
    payload = typed_speech_scenario_payload("partial-typed")
    payload["decision_tree"].append(
        {
            "node_id": "legacy-child",
            "condition": "Agent confirms the request",
            "action": "Caller continues",
        }
    )
    assert (await client.post("/scenarios", json=payload)).status_code == 201

    response = await client.post(
        "/scenarios/partial-typed/review",
        json={"action": "approve", "reviewer": "critic"},
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["condition_evidence_mode"] == "harness_evidence"
    assert detail["scenarios"][0]["scenario_id"] == "partial-typed"
    violations = detail["scenarios"][0]["violations"]
    assert any(
        violation["code"] == "legacy_node_in_harness" and violation["node_id"] == "legacy-child"
        for violation in violations
    )
    assert "RID-123" not in response.text
    stored = (await client.get("/scenarios/partial-typed")).json()
    assert stored["status"] == "needs_edit"
    assert stored["scenario"]["review"]["status"] == "needs_edit"


async def test_valid_typed_scenario_can_be_approved(client):
    payload = typed_speech_scenario_payload("typed-approved")
    assert (await client.post("/scenarios", json=payload)).status_code == 201

    approved = await client.post(
        "/scenarios/typed-approved/review",
        json={"action": "approve", "reviewer": "critic"},
    )

    assert approved.status_code == 200, approved.text
    assert approved.json()["status"] == "approved"


async def test_scenario_mutation_invalidates_prior_approval(client):
    payload = typed_speech_scenario_payload("typed-edited")
    payload["review"] = {
        "status": "approved",
        "reviewer": "forged-client-review",
    }
    created = await client.post("/scenarios", json=payload)
    assert created.status_code == 201
    assert created.json()["status"] == "pending"

    approved = await client.post(
        "/scenarios/typed-edited/review",
        json={"action": "approve", "reviewer": "real-reviewer"},
    )
    assert approved.status_code == 200

    payload["user_goal"] = "Get help with a changed delivery"
    updated = await client.put("/scenarios/typed-edited", json=payload)
    assert updated.status_code == 200
    body = updated.json()
    assert body["status"] == "needs_edit"
    assert body["scenario"]["review"]["status"] == "needs_edit"
    assert body["scenario"]["review"]["reviewer"] is None
    assert body["scenario"]["review"]["reviewed_at"] is None

    missing = await client.put(
        "/scenarios/not-created", json=payload | {"scenario_id": "not-created"}
    )
    assert missing.status_code == 404
