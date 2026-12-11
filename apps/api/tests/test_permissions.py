"""Each role can do only its allowed actions (403 for the wrong role, 409 for the wrong state)."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

REASON = "Checked the documents and photos carefully."
ACTIONS: dict[str, tuple[str, dict[str, Any]]] = {
    "refer": ("refer-to-siu", {"reason": REASON}),
    "approve": ("decision", {"outcome": "approved", "reason": REASON}),
    "deny": ("decision", {"outcome": "denied_fraud", "reason": REASON}),
    "close": ("decision", {"outcome": "closed_insufficient_info", "reason": REASON}),
    "request_info": ("request-info", {"reason": "Need the repair estimate"}),
}

# (role, claim, action) -> expected status
MATRIX = [
    ("adjuster", "scored_medium", "refer", 200),
    ("adjuster", "scored_medium", "approve", 200),
    ("adjuster", "scored_medium", "deny", 403),
    ("adjuster", "in_review_mine", "request_info", 200),
    ("adjuster", "in_review_other", "approve", 403),
    ("adjuster", "siu_unassigned", "approve", 409),
    ("adjuster", "decided_fraud", "approve", 409),
    ("investigator", "siu_unassigned", "deny", 200),
    ("investigator", "siu_mine", "approve", 200),
    ("investigator", "siu_mine", "request_info", 200),
    ("investigator", "scored_medium", "refer", 403),
    ("investigator", "scored_medium", "approve", 409),
    ("supervisor", "scored_medium", "refer", 200),
    ("supervisor", "scored_medium", "approve", 403),
    ("supervisor", "siu_unassigned", "deny", 403),
    ("supervisor", "in_review_mine", "request_info", 403),
]


@pytest.mark.parametrize(("role", "claim", "action", "expected"), MATRIX)
def test_role_permission_matrix(
    client: TestClient, world: Any, role: str, claim: str, action: str, expected: int
) -> None:
    path, body = ACTIONS[action]
    r = client.post(
        f"/api/v1/claims/{world.claims[claim]}/{path}", json=body, headers=world.token(client, role)
    )
    assert r.status_code == expected, (role, claim, action, r.json())


def test_assign_rules(client: TestClient, world: Any) -> None:
    adj, sup, inv = (world.token(client, r) for r in ("adjuster", "supervisor", "investigator"))
    claim = world.claims["scored_low"]
    # adjusters can only assign to themselves
    r = client.post(
        f"/api/v1/claims/{claim}/assign",
        json={"assignee_id": world.users["adjuster2"]},
        headers=adj,
    )
    assert r.status_code == 409
    assert (
        client.post(
            f"/api/v1/claims/{claim}/assign",
            json={"assignee_id": world.users["adjuster"]},
            headers=adj,
        ).status_code
        == 200
    )
    # investigators can't take adjuster-lane claims; supervisors assign anyone to the right lane
    r = client.post(
        f"/api/v1/claims/{world.claims['scored_high']}/assign",
        json={"assignee_id": world.users["investigator"]},
        headers=inv,
    )
    assert r.status_code == 403
    r = client.post(
        f"/api/v1/claims/{world.claims['siu_unassigned']}/assign",
        json={"assignee_id": world.users["adjuster"]},
        headers=sup,
    )
    assert r.status_code == 409  # SIU-lane claims need an investigator
    r = client.post(
        f"/api/v1/claims/{world.claims['siu_unassigned']}/assign",
        json={"assignee_id": world.users["investigator"]},
        headers=sup,
    )
    assert r.status_code == 200


@pytest.mark.parametrize("role", ["adjuster", "investigator"])
def test_supervisor_only_pages(client: TestClient, world: Any, role: str) -> None:
    h = world.token(client, role)
    for path in ("/api/v1/team/overview", "/api/v1/audit", "/api/v1/model"):
        assert client.get(path, headers=h).status_code == 403


def test_allowed_actions_follow_role_and_state(client: TestClient, world: Any) -> None:
    adj = client.get(
        f"/api/v1/claims/{world.claims['scored_high']}", headers=world.token(client, "adjuster")
    ).json()
    assert {"assign", "refer_to_siu", "approve"} <= set(
        adj["allowed_actions"]
    ) and "deny_fraud" not in adj["allowed_actions"]
    inv = client.get(
        f"/api/v1/claims/{world.claims['siu_unassigned']}",
        headers=world.token(client, "investigator"),
    ).json()
    assert "deny_fraud" in inv["allowed_actions"]
    sup = client.get(
        f"/api/v1/claims/{world.claims['scored_high']}", headers=world.token(client, "supervisor")
    ).json()
    assert "approve" not in sup["allowed_actions"] and "assign" in sup["allowed_actions"]
