"""The scorer loads the committed bundle and serves scores (no database needed)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from triage_scorer.main import ScorerSettings, create_app

REPO = Path(__file__).resolve().parents[3]
ARTIFACTS = REPO / "ml" / "artifacts"
pytestmark = pytest.mark.skipif(not (ARTIFACTS / "LATEST").exists(), reason="no committed bundle")

CLAIM = {
    "Fault": "Policy Holder",
    "BasePolicy": "All Perils",
    "VehicleCategory": "Sedan",
    "VehiclePrice": "20000 to 29000",
    "Make": "Honda",
    "AgeOfVehicle": "7 years",
    "Deductible": 400,
    "Days_Policy_Accident": "more than 30",
    "Days_Policy_Claim": "more than 30",
    "PastNumberOfClaims": "none",
    "AddressChange_Claim": "no change",
    "NumberOfCars": "1 vehicle",
    "AgentType": "External",
    "PoliceReportFiled": "No",
    "WitnessPresent": "No",
    "AccidentArea": "Urban",
    "claim_gap_days": 5,
}


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app(ScorerSettings(artifacts_dir=str(ARTIFACTS), database_url=None)))


def test_health_reports_the_committed_model(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_version"] == (ARTIFACTS / "LATEST").read_text().strip()
    assert body["tier_basis"] == "bundle"  # no database: bundle thresholds


def test_score_returns_tier_percentile_reasons_and_version(client: TestClient) -> None:
    body = client.post("/score", json={"claims": [{"id": 1, "features": CLAIM}]}).json()
    r = body["results"][0]
    assert r["ok"] and r["id"] == 1
    assert r["tier"] in ("high", "medium", "low")
    assert 0 <= r["percentile"] <= 99
    assert len(r["reasons"]) <= 3 and all(x["sentence"] for x in r["reasons"])
    assert r["model_version"] == body["model_version"]
    assert r["feature_vector"]


def test_one_bad_claim_does_not_fail_the_batch(client: TestClient) -> None:
    bad = {**CLAIM, "Fault": None}
    body = client.post(
        "/score", json={"claims": [{"id": "a", "features": CLAIM}, {"id": "b", "features": bad}]}
    ).json()
    good, failed = body["results"]
    assert good["ok"] is True
    assert failed["ok"] is False and "Fault" in failed["error"]


def test_scorer_ignores_fields_the_model_does_not_use(client: TestClient) -> None:
    # synthetic display fields (names, amounts) never reach the model; extra keys are ignored
    noisy = {**CLAIM, "claimant_name": "Someone", "claim_amount": 12345, "FraudFound_P": 1}
    a = client.post("/score", json={"claims": [{"features": CLAIM}]}).json()["results"][0]
    b = client.post("/score", json={"claims": [{"features": noisy}]}).json()["results"][0]
    assert a["raw_score"] == b["raw_score"]


def test_model_summary_has_the_model_card_headline(client: TestClient) -> None:
    body = client.get("/model").json()
    assert body["test_period"]["pr_auc"]["value"] > 0
    assert "siu_referral" in body["fairness"]
    assert "Age" not in body["features"]
