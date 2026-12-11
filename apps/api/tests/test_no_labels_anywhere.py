"""Ground truth never leaves the database: every route, as every role, with a planted canary.

The canary (dataset row id 987654321) sits in truth.ground_truth for every claim. No response may
contain it, any label-like key, or a raw probability.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from fastapi.testclient import TestClient

FORBIDDEN_KEYS = re.compile(
    r'"(fraud_found|ground_truth|is_fraud|fraudfound_p|risk_score|raw_score|dataset_row_id)"', re.I
)
CANARY = "987654321"


def _check(body: str, where: str) -> None:
    assert CANARY not in body, where
    assert not FORBIDDEN_KEYS.search(body), where


@pytest.mark.parametrize("role", ["adjuster", "investigator", "supervisor"])
def test_no_route_returns_labels_or_probabilities(
    client: TestClient, world: Any, role: str
) -> None:
    from triage_api.main import create_app

    h = world.token(client, role)
    cid = world.claims["decided_fraud"]
    params = {"claim_id": str(cid), "chunk_id": "1"}
    checked = 0
    # enumerate from the OpenAPI schema: it lists every route, however routers are nested
    for path, ops in create_app().openapi()["paths"].items():
        if "get" not in ops:
            continue
        url = path
        for k, v in params.items():
            url = url.replace("{" + k + "}", v)
        if path.endswith("/policies/lookup"):
            url += f"?policy_number={world.policy_number}"
        r = client.get(url, headers=h)
        assert r.status_code in (200, 202, 403), (path, r.status_code)
        if r.status_code == 200:
            _check(r.text, f"GET {path} as {role}")
            checked += 1
    # every queue view, and the action responses
    for view in ("adjuster", "siu", "open", "decided", "all"):
        _check(
            client.get(f"/api/v1/claims?view={view}&page_size=100", headers=h).text, f"queue {view}"
        )
    r = client.post(
        f"/api/v1/claims/{world.claims['scored_low']}/notes", json={"body": "note"}, headers=h
    )
    _check(r.text, "POST note")
    assert checked >= (11 if role == "supervisor" else 8)
