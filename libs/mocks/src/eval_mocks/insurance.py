"""Hand-written use case: Allied Insurance policy & claims support (en-US).

Deterministic mock tools over collections:
- ``policyholders`` (identity & verification)
- ``policies`` (coverage limits & deductibles)
- ``claims`` (active claims & settlement status)
- ``roadside_dispatches`` (emergency towing & jumpstart requests)
- ``tickets`` (adjuster escalation tickets)
"""

from __future__ import annotations

from typing import Any

from .db import ScenarioDB
from .executor import MockTool

__all__ = [
    "INSURANCE_IGNORE_FIELDS",
    "insurance_toolset",
]

INSURANCE_IGNORE_FIELDS: frozenset[str] = frozenset(
    {"claims.*.created_at", "roadside_dispatches.*.created_at", "tickets.*.created_at"}
)

_TIMESTAMP = "2026-01-01T00:00:00Z"


def _err(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


def _verify_policyholder(db: ScenarioDB, args: dict[str, Any]) -> dict[str, Any]:
    policy_number = str(args.get("policy_number", ""))
    dob = str(args.get("dob", ""))
    holder = db.get("policyholders", policy_number)
    if holder is None or str(holder.get("dob", "")) != dob:
        return _err("IDENTITY_MISMATCH", "Policy number and date of birth do not match records.")
    db.set_field("policyholders", policy_number, "verified", True)
    if db.executor is not None:
        db.executor.set_auth_level(1)
    return {
        "verified": True,
        "auth_tier": 1,
        "name": holder.get("name", "Policyholder"),
        "policy_number": policy_number,
        "active": holder.get("active", True),
    }


def _get_policy_coverage(db: ScenarioDB, args: dict[str, Any]) -> dict[str, Any]:
    policy_number = str(args.get("policy_number", ""))
    cov_type = str(args.get("coverage_type", "all"))
    policy = db.get("policies", policy_number)
    if policy is None:
        return _err("NOT_FOUND", f"No policy coverage record found for {policy_number}.")
    return {"policy_number": policy_number, "coverage_type": cov_type, "details": policy}


def _file_insurance_claim(db: ScenarioDB, args: dict[str, Any]) -> dict[str, Any]:
    policy_number = str(args.get("policy_number", ""))
    incident_type = str(args.get("incident_type", "collision"))
    loc = str(args.get("incident_location", "Unknown"))
    desc = str(args.get("description", ""))

    existing_claims = db.list("claims")
    claim_id = f"CLM-{len(existing_claims) + 1:06d}"
    record = {
        "claim_id": claim_id,
        "policy_number": policy_number,
        "incident_type": incident_type,
        "incident_location": loc,
        "description": desc,
        "status": "filed",
        "created_at": _TIMESTAMP,
    }
    db.insert("claims", claim_id, record)
    return {"claim_id": claim_id, "status": "filed", "message": "Claim successfully registered."}


def _get_claim_status(db: ScenarioDB, args: dict[str, Any]) -> dict[str, Any]:
    claim_id = str(args.get("claim_id", ""))
    claim = db.get("claims", claim_id)
    if claim is None:
        return _err("NOT_FOUND", f"No claim found with ID {claim_id}.")
    return {"claim": claim}


def _request_roadside_tow(db: ScenarioDB, args: dict[str, Any]) -> dict[str, Any]:
    policy_number = str(args.get("policy_number", ""))
    pickup_location = str(args.get("pickup_location", ""))
    service_type = str(args.get("service_type", "tow"))
    vehicle = str(args.get("vehicle_make_model", ""))

    existing_dispatches = db.list("roadside_dispatches")
    dispatch_id = f"TOW-{len(existing_dispatches) + 1:05d}"
    record = {
        "dispatch_id": dispatch_id,
        "policy_number": policy_number,
        "pickup_location": pickup_location,
        "service_type": service_type,
        "vehicle": vehicle,
        "status": "dispatched",
        "eta_min": 25,
        "created_at": _TIMESTAMP,
    }
    db.insert("roadside_dispatches", dispatch_id, record)
    return {
        "dispatch_id": dispatch_id,
        "status": "dispatched",
        "eta_min": 25,
        "message": f"Roadside assistance ({service_type}) dispatched. Estimated arrival: 25 mins.",
    }


def _escalate_to_claims_adjuster(db: ScenarioDB, args: dict[str, Any]) -> dict[str, Any]:
    policy_number = str(args.get("policy_number", ""))
    summary = str(args.get("issue_summary", ""))
    urgency = str(args.get("urgency", "standard"))

    existing_tickets = db.list("tickets")
    ticket_id = f"ADJ-{len(existing_tickets) + 1:05d}"
    record = {
        "ticket_id": ticket_id,
        "policy_number": policy_number,
        "issue_summary": summary,
        "urgency": urgency,
        "created_at": _TIMESTAMP,
    }
    db.insert("tickets", ticket_id, record)
    return {
        "ticket_id": ticket_id,
        "status": "escalated",
        "message": f"Ticket {ticket_id} created. A senior adjuster will contact the policyholder.",
    }


def insurance_toolset() -> list[MockTool]:
    """Construct a fresh list of MockTools for the insurance domain."""
    return [
        MockTool(name="verify_policyholder", fn=_verify_policyholder, is_write=True, required_auth_level=0),
        MockTool(name="get_policy_coverage", fn=_get_policy_coverage, is_write=False, required_auth_level=1),
        MockTool(name="file_insurance_claim", fn=_file_insurance_claim, is_write=True, required_auth_level=1),
        MockTool(name="get_claim_status", fn=_get_claim_status, is_write=False, required_auth_level=0),
        MockTool(name="request_roadside_tow", fn=_request_roadside_tow, is_write=True, required_auth_level=1),
        MockTool(name="escalate_to_claims_adjuster", fn=_escalate_to_claims_adjuster, is_write=True, required_auth_level=0),
    ]
