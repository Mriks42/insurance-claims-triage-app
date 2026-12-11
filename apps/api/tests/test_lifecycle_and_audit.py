"""The claim lifecycle end to end, with an audit entry for every change and every view."""

from __future__ import annotations

from typing import Any

from claims_core.models import AuditLog
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

REASON = "Checked the documents and photos carefully."


def audit_actions(claim_id: int) -> list[str]:
    from claims_core.settings import get_settings

    with Session(create_engine(get_settings().owner_database_url or "")) as s:
        return list(
            s.scalars(
                select(AuditLog.action).where(AuditLog.claim_id == claim_id).order_by(AuditLog.id)
            )
        )


def test_full_lifecycle_adjuster_to_siu_to_decision(client: TestClient, world: Any) -> None:
    adj, inv = world.token(client, "adjuster"), world.token(client, "investigator")
    cid = world.claims["scored_medium"]
    base = f"/api/v1/claims/{cid}"
    r = client.post(f"{base}/assign", json={"assignee_id": world.users["adjuster"]}, headers=adj)
    assert r.json()["case"]["status"] == "in_review"
    r = client.post(
        f"{base}/request-info",
        json={"reason": "Need the repair estimate", "due_days": 5},
        headers=adj,
    )
    assert r.json()["case"]["status"] == "pending_info" and r.json()["tasks"][0]["status"] == "open"
    r = client.post(f"{base}/resume", json={}, headers=adj)
    assert r.json()["case"]["status"] == "in_review" and r.json()["tasks"][0]["status"] == "done"
    r = client.post(
        f"{base}/refer-to-siu", json={"reason": "Damage doesn't match the account"}, headers=adj
    )
    assert r.json()["case"]["status"] == "referred_to_siu" and r.json()["case"]["assignee"] is None
    r = client.post(
        f"{base}/assign", json={"assignee_id": world.users["investigator"]}, headers=inv
    )
    assert r.status_code == 200
    r = client.post(
        f"{base}/decision", json={"outcome": "denied_fraud", "reason": REASON}, headers=inv
    )
    body = r.json()
    assert (
        body["case"]["status"] == "denied_fraud"
        and body["decision"]["decided_by"]["name"] == "Sam Okafor"
    )
    assert body["allowed_actions"] == ["add_note"]
    actions = audit_actions(cid)
    assert actions.count("case.status_changed") == 5 and actions.count("case.assigned") == 2
    assert "decision.created" in actions and "task.created" in actions


def test_viewing_a_claim_is_audited(client: TestClient, world: Any) -> None:
    cid = world.claims["scored_low"]
    client.get(f"/api/v1/claims/{cid}", headers=world.token(client, "supervisor"))
    assert "claim.viewed" in audit_actions(cid)


def test_a_refetching_tab_is_one_view_per_person(client: TestClient, world: Any) -> None:
    cid = world.claims["scored_low"]
    sup, adj = world.token(client, "supervisor"), world.token(client, "adjuster")
    for _ in range(3):
        client.get(f"/api/v1/claims/{cid}", headers=sup)
    client.get(f"/api/v1/claims/{cid}", headers=adj)
    assert audit_actions(cid).count("claim.viewed") == 2


def test_decisions_need_a_reason(client: TestClient, world: Any) -> None:
    r = client.post(
        f"/api/v1/claims/{world.claims['scored_medium']}/decision",
        json={"outcome": "approved", "reason": "ok"},
        headers=world.token(client, "adjuster"),
    )
    assert r.status_code == 422


def test_high_tier_approval_needs_explicit_confirmation(client: TestClient, world: Any) -> None:
    adj = world.token(client, "adjuster")
    url = f"/api/v1/claims/{world.claims['scored_high']}/decision"
    r = client.post(url, json={"outcome": "approved", "reason": REASON}, headers=adj)
    assert r.status_code == 409 and "High-tier" in r.json()["detail"]
    r = client.post(
        url, json={"outcome": "approved", "reason": REASON, "confirm_high_risk": True}, headers=adj
    )
    assert r.status_code == 200 and r.json()["case"]["status"] == "approved"


def test_stale_version_is_rejected(client: TestClient, world: Any) -> None:
    adj = world.token(client, "adjuster")
    cid = world.claims["scored_low"]
    version = client.get(f"/api/v1/claims/{cid}", headers=adj).json()["case"]["version"]
    assert (
        client.post(
            f"/api/v1/claims/{cid}/assign",
            json={"assignee_id": world.users["adjuster"], "version": version},
            headers=adj,
        ).status_code
        == 200
    )
    r = client.post(
        f"/api/v1/claims/{cid}/refer-to-siu",
        json={"reason": "Second look needed", "version": version},
        headers=adj,
    )
    assert r.status_code == 409 and "reload" in r.json()["detail"]


def test_notes_and_activity(client: TestClient, world: Any) -> None:
    sup = world.token(client, "supervisor")
    cid = world.claims["scored_low"]
    assert (
        client.post(
            f"/api/v1/claims/{cid}/notes", json={"body": "Please prioritise"}, headers=sup
        ).status_code
        == 201
    )
    act = client.get(f"/api/v1/claims/{cid}/activity", headers=sup).json()
    assert (
        act["notes"][0]["body"] == "Please prioritise"
        and act["notes"][0]["author"] == "Priya Natarajan"
    )
    assert any(e["action"] == "note.added" for e in act["events"])
