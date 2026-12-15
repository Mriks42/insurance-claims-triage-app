"""Queue views and filters, the facts panel, filing a claim, team overview."""

from __future__ import annotations

import datetime as dt
from typing import Any

from claims_core import jobs
from claims_core.models import ClaimFeatures, Job
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session


def _numbers(page: dict[str, Any]) -> set[int]:
    return {r["id"] for r in page["rows"]}


def test_default_views_per_role(client: TestClient, world: Any) -> None:
    c = world.claims
    adj = client.get("/api/v1/claims", headers=world.token(client, "adjuster")).json()
    assert adj["view"] == "adjuster"
    assert {c["scored_high"], c["in_review_mine"], c["pending_mine"]} <= _numbers(adj)
    assert not ({c["in_review_other"], c["siu_unassigned"], c["decided_fraud"]} & _numbers(adj))
    inv = client.get("/api/v1/claims", headers=world.token(client, "investigator")).json()
    assert _numbers(inv) == {c["siu_unassigned"], c["siu_mine"]}
    sup = client.get("/api/v1/claims", headers=world.token(client, "supervisor")).json()
    assert c["in_review_other"] in _numbers(sup) and c["decided_fraud"] not in _numbers(sup)
    assert c["future_arrival"] not in _numbers(
        client.get("/api/v1/claims?view=all", headers=world.token(client, "supervisor")).json()
    )


def test_queue_rows_are_plain_english(client: TestClient, world: Any) -> None:
    rows = client.get("/api/v1/claims", headers=world.token(client, "adjuster")).json()["rows"]
    top = rows[0]  # sorted by risk: the High claim first
    assert top["tier"] == "high" and top["top_reason"] == "Policyholder was at fault"
    assert top["reasons"][0] == top["top_reason"] and len(top["reasons"]) <= 2
    assert "risk_score" not in top and "raw_score" not in top


def test_filters_search_sort_and_pages(client: TestClient, world: Any) -> None:
    sup = world.token(client, "supervisor")
    high = client.get("/api/v1/claims?view=open&tier=high", headers=sup).json()
    assert all(r["tier"] == "high" for r in high["rows"]) and high["total"] == 3
    mine = client.get(
        "/api/v1/claims?view=all&assigned=me", headers=world.token(client, "adjuster")
    ).json()
    assert _numbers(mine) == {world.claims["in_review_mine"], world.claims["pending_mine"]}
    overdue = client.get("/api/v1/claims?view=open&overdue=true", headers=sup).json()
    assert _numbers(overdue) == {world.claims["in_review_mine"]}  # filed 20 days ago, 14-day SLA
    found = client.get("/api/v1/claims?view=all&q=Test%20Claimant%201", headers=sup).json()
    assert found["total"] >= 1
    paged = client.get(
        "/api/v1/claims?view=all&page_size=2&page=2&sort=filed_at&direction=asc", headers=sup
    ).json()
    assert len(paged["rows"]) == 2 and paged["page"] == 2


def test_facts_panel_is_computed_from_the_database(client: TestClient, world: Any) -> None:
    sup = world.token(client, "supervisor")
    facts = client.get(f"/api/v1/claims/{world.claims['scored_high']}/facts", headers=sup).json()
    by_key = {f["key"]: f for f in facts["facts"]}
    assert (
        by_key["accident_to_filing"]["value"] == 2
        and by_key["accident_to_filing"]["source"] == "Claim intake"
    )
    assert by_key["police_report"]["text"] == "No police report filed"
    assert by_key["address_change"]["text"] == "No address change on record"
    assert all(f["source"] for f in facts["facts"])
    flags = {f["id"]: f for f in facts["red_flags"]}
    assert "at_fault_no_report" in flags and "no_report_no_witness" in flags
    assert flags["at_fault_no_report"]["guideline"]["doc_title"].startswith("Staged Accident")
    assert 0 <= flags["no_report_no_witness"]["base_rate"] <= 1
    similar = facts["similar_claims"]
    assert (
        similar and similar[0]["claim_id"] == world.claims["decided_fraud"]
    )  # nearest decided claim
    assert similar[0]["outcome"] == "denied_fraud" and similar[0]["simulated"] is True


def test_filing_a_claim_derives_model_inputs_and_queues_scoring(
    client: TestClient, world: Any
) -> None:
    adj = world.token(client, "adjuster")
    lookup = client.get(
        f"/api/v1/policies/lookup?policy_number={world.policy_number}", headers=adj
    ).json()
    assert lookup["vehicle"] == "Honda Accord (sedan), 7 years old"  # a policy feed with a model
    accident = dt.datetime.now(dt.UTC).date() - dt.timedelta(days=3)
    r = client.post(
        "/api/v1/claims",
        headers=adj,
        json={
            "policy_number": world.policy_number,
            "accident_date": accident.isoformat(),
            "accident_city": "Austin",
            "accident_state": "TX",
            "accident_area": "urban",
            "description": "Rear-ended at a red light on 5th Street.",
            "police_report_filed": True,
            "witness_present": False,
            "injuries_reported": False,
            "fault": "not_sure",
            "claim_amount": 3200,
        },
    )
    assert r.status_code == 201, r.text
    cid = r.json()["id"]
    from claims_core.settings import get_settings

    with Session(create_engine(get_settings().owner_database_url or "")) as s:
        f = s.get(ClaimFeatures, cid)
        assert f is not None
        assert (
            f.features["Fault"] == "Policy Holder" and "provisional" in f.feature_sources["Fault"]
        )
        assert (
            f.features["Days_Policy_Accident"] == "15 to 30"
        )  # policy started 20 days ago, accident 3 days ago
        assert (
            f.features["AddressChange_Claim"] == "under 6 months"
            and f.features["claim_gap_days"] == 3
        )
        assert f.features["PoliceReportFiled"] == "Yes"
        job = s.scalars(select(Job).where(Job.type == "score_claim")).first()
        assert job is not None and job.payload["claim_id"] == cid
    assert client.get(f"/api/v1/claims/{cid}", headers=adj).status_code == 200


def test_filing_errors_and_the_intake_service_token(client: TestClient, world: Any) -> None:
    body = {
        "policy_number": "POL-00000000",
        "accident_date": dt.datetime.now(dt.UTC).date().isoformat(),
        "accident_city": "Austin",
        "accident_state": "TX",
        "accident_area": "rural",
        "description": "Hit a deer on a country road.",
        "police_report_filed": False,
        "witness_present": False,
        "injuries_reported": False,
        "fault": "me",
    }
    assert (
        client.post(
            "/api/v1/claims", json=body, headers=world.token(client, "adjuster")
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/v1/claims",
            json={**body, "policy_number": world.policy_number},
            headers=world.token(client, "investigator"),
        ).status_code
        == 403
    )
    machine = {"Authorization": "Bearer test-intake-token"}
    r = client.post(
        "/api/v1/claims", json={**body, "policy_number": world.policy_number}, headers=machine
    )
    assert r.status_code == 201
    cid = r.json()["id"]
    assert (
        client.post(
            f"/api/v1/claims/{cid}/attachments",
            headers=machine,
            json={"type": "call_recording", "url": "s3://calls/1.wav", "metadata": {"seconds": 95}},
        ).status_code
        == 201
    )
    assert (
        client.post(
            f"/api/v1/claims/{cid}/tasks",
            headers=machine,
            json={"type": "callback", "title": "Urgent callback requested", "priority": 1},
        ).status_code
        == 201
    )
    assert (
        client.get(f"/api/v1/claims/{cid}", headers=world.token(client, "supervisor")).json()[
            "source"
        ]
        == "phone"
    )


def test_team_overview_uses_decisions_not_labels(client: TestClient, world: Any) -> None:
    o = client.get("/api/v1/team/overview", headers=world.token(client, "supervisor")).json()
    assert o["open_by_tier"]["high"] == 3
    assert o["confirmed_fraud_rate_by_tier"]["high"] == {
        "decided": 1,
        "denied_fraud": 1,
        "rate": 1.0,
    }
    assert o["overdue"] == 1 and o["decisions"]["simulated"] == 1
    names = {w["user"]["name"] for w in o["workload"]}
    assert {"Dana Reyes", "Sam Okafor"} <= names
    (recent,) = o["recent_decisions"]
    assert recent["outcome"] == "denied_fraud" and recent["simulated"] is True
    assert set(recent) >= {"claim_number", "decided_by", "decided_at", "tier"}


def test_brief_is_requested_on_demand(client: TestClient, world: Any) -> None:
    sup = world.token(client, "supervisor")
    r = client.get(f"/api/v1/claims/{world.claims['decided_fraud']}/brief", headers=sup).json()
    assert r["status"] == "pending"
    from claims_core.settings import get_settings

    with Session(create_engine(get_settings().owner_database_url or "")) as s:
        job = s.scalars(select(Job).where(Job.type == "generate_brief")).first()
        assert job is not None and job.priority == jobs.PRIORITY_INTERACTIVE


def test_opening_a_claim_moves_its_queued_brief_up(client: TestClient, world: Any) -> None:
    from claims_core.settings import get_settings

    engine = create_engine(get_settings().owner_database_url or "")
    cid = world.claims["scored_high"]
    with Session(engine) as s, s.begin():
        job_id = jobs.enqueue(s, "generate_brief", {"claim_id": cid}).id  # the seeded backlog
    client.get(f"/api/v1/claims/{cid}/brief", headers=world.token(client, "adjuster"))
    with Session(engine) as s:
        job = s.get(Job, job_id)
        assert job is not None and job.priority == jobs.PRIORITY_INTERACTIVE
        n = s.scalar(select(func.count()).select_from(Job).where(Job.type == "generate_brief"))
        assert n == 1  # moved up, not duplicated
