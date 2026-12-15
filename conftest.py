"""Shared test fixtures (API and worker): a migrated `triage_test` database with a small team and claims.

Needs the docker compose `db` service (port 5433); tests skip when it isn't running. No LLM calls
(LLM_PROVIDER=template) and no model downloads (EMBEDDER=hashing).
"""

from __future__ import annotations

import datetime as dt
import os
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

OWNER = os.environ.get(
    "TEST_OWNER_DATABASE_URL",
    "postgresql+psycopg://triage_owner:triage_owner@localhost:5433/triage_test",
)
APP = os.environ.get(
    "TEST_APP_DATABASE_URL", "postgresql+psycopg://triage_app:triage_app@localhost:5433/triage_test"
)
TRUTH = os.environ.get(
    "TEST_TRUTH_DATABASE_URL",
    "postgresql+psycopg://triage_truth:triage_truth@localhost:5433/triage_test",
)
os.environ.update(
    DATABASE_URL=APP,
    TRUTH_DATABASE_URL=TRUTH,
    OWNER_DATABASE_URL=OWNER,
    EMBEDDER="hashing",
    LLM_PROVIDER="template",
    DEMO_MODE="true",
    JWT_SECRET="test-secret-at-least-thirty-two-bytes-long",
    INTAKE_SERVICE_TOKEN="test-intake-token",
    SCORER_URL="http://127.0.0.1:9",
)

from claims_core.settings import get_settings  # noqa: E402

get_settings.cache_clear()

from claims_core import facts  # noqa: E402
from claims_core.embeddings import HashingEmbedder  # noqa: E402
from claims_core.enums import CaseStatus, ClaimSource, DecisionOutcome, Fault, Role, Tier  # noqa: E402
from claims_core.guidelines import load_chunks  # noqa: E402
from claims_core.models import (  # noqa: E402
    Base,
    Case,
    Claim,
    Claimant,
    ClaimFeatures,
    Decision,
    GroundTruth,
    GuidelineChunk,
    Policy,
    Score,
    User,
)
from claims_core.security import hash_password  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine, select, text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

REPO = Path(__file__).resolve().parent
CANARY_ROW_ID = 987654321  # planted in truth.ground_truth; must never appear in any response
FEATURES = {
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


def _reachable() -> bool:
    try:
        with create_engine(OWNER).connect() as c:
            c.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def migrated() -> None:
    if not _reachable():
        if os.environ.get("REQUIRE_TEST_DB"):  # CI: a missing database is a failure, not a skip
            pytest.fail("REQUIRE_TEST_DB is set but the test database is not reachable")
        pytest.skip("test database not running (docker compose up -d db)")
    env = {**os.environ, "OWNER_DATABASE_URL": OWNER}
    cfg = str(REPO / "apps" / "api" / "alembic.ini")
    subprocess.run(
        ["alembic", "-c", cfg, "downgrade", "base"], check=True, env=env, capture_output=True
    )
    subprocess.run(
        ["alembic", "-c", cfg, "upgrade", "head"], check=True, env=env, capture_output=True
    )


@dataclass
class World:
    users: dict[str, int]  # key -> user id
    claims: dict[str, int]  # name -> claim id
    policy_number: str

    def token(self, client: TestClient, role: str) -> dict[str, str]:
        r = client.post("/api/v1/auth/demo", json={"role": role})
        assert r.status_code == 200, r.text
        return {"Authorization": f"Bearer {r.json()['access_token']}"}


class Factory:
    def __init__(self, session: Session):
        self.s = session
        self.n = 0

    def policy(self, **kw: Any) -> Policy:
        self.n += 1
        claimant = Claimant(
            full_name=f"Test Claimant {self.n}",
            email=f"c{self.n}@example.com",
            phone="(555) 555-0100",
            address_line1="1 Test St",
            city="Testville",
            state="TX",
            postal_code="75001",
        )
        self.s.add(claimant)
        self.s.flush()
        p = Policy(
            policy_number=kw.pop("policy_number", f"POL-{10000000 + self.n}"),
            claimant_id=claimant.id,
            start_date=kw.pop("start_date", dt.date(2025, 1, 1)),
            coverage=kw.pop("coverage", "All Perils"),
            vehicle_make="Honda",
            vehicle_make_display="Honda",
            vehicle_model="Accord",
            vehicle_year=2019,
            vehicle_category="Sedan",
            vehicle_price_band="20000 to 29000",
            vehicle_value=kw.pop("vehicle_value", 25000),
            vehicle_age_band="7 years",
            deductible=kw.pop("deductible", 400),
            agent_type="External",
            number_of_cars=1,
            number_of_cars_band="1 vehicle",
            address_changed_on=kw.pop("address_changed_on", None),
            address_change_band="no change",
            past_claims_count=kw.pop("past_claims_count", 0),
            past_claims_band="none",
        )
        self.s.add(p)
        self.s.flush()
        return p

    def claim(
        self,
        *,
        tier: str = "medium",
        percentile: int = 85,
        status: CaseStatus = CaseStatus.SCORED,
        assignee: User | None = None,
        filed_days_ago: float = 3,
        accident_days_before_filing: int = 2,
        embedding: list[float] | None = None,
        policy: Policy | None = None,
        previous: CaseStatus | None = None,
        police: bool = False,
        witness: bool = False,
        fault: Fault = Fault.POLICY_HOLDER,
    ) -> Claim:
        policy = policy or self.policy()
        now = dt.datetime.now(dt.UTC)
        filed = now - dt.timedelta(days=filed_days_ago)
        c = Claim(
            claim_number=f"CLM-T-{self.n:05d}-{tier}",
            claimant_id=policy.claimant_id,
            policy_id=policy.id,
            source=ClaimSource.WEB,
            accident_date=filed.date() - dt.timedelta(days=accident_days_before_filing),
            filed_at=filed,
            accident_city="Dallas",
            accident_state="TX",
            accident_area="Urban",
            description="The claimant reports a collision in Dallas.",
            fault=fault,
            police_report_filed=police,
            witness_present=witness,
            claim_amount=Decimal("4200.00"),
            is_seeded=False,
        )
        self.s.add(c)
        self.s.flush()
        self.s.add(
            ClaimFeatures(
                claim_id=c.id,
                features=FEATURES,
                feature_sources={k: "test" for k in FEATURES},
                embedding=embedding or [0.0] * 5,
                model_version="test",
            )
        )
        self.s.add(
            Score(
                claim_id=c.id,
                model_version="test",
                risk_score=0.1,
                raw_score=float(percentile) / 10,
                tier=Tier(tier),
                percentile=percentile,
                tier_basis="deployment_reference",
                is_current=True,
                reason_codes=[
                    {
                        "feature": "Fault",
                        "value": "Policy Holder",
                        "sentence": "Policyholder was at fault",
                        "contribution": 0.5,
                    }
                ],
            )
        )
        self.s.add(
            Case(
                claim_id=c.id,
                status=status,
                previous_status=previous,
                assignee_id=assignee.id if assignee else None,
                opened_at=filed,
                sla_due_at=filed + dt.timedelta(days=14),
                priority=3,
                closed_at=now if status in (CaseStatus.APPROVED, CaseStatus.DENIED_FRAUD) else None,
                paused_at=now if status == CaseStatus.PENDING_INFO else None,
            )
        )
        self.s.flush()
        return c


@pytest.fixture
def world(migrated: None) -> Iterator[World]:
    owner = create_engine(OWNER)
    tables = ", ".join(t.fullname for t in Base.metadata.sorted_tables)
    with owner.begin() as conn:
        conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    facts._base_rates = None
    with Session(owner) as s, s.begin():
        users = {}
        for key, name, role, demo in [
            ("adjuster", "Dana Reyes", Role.ADJUSTER, True),
            ("adjuster2", "Jordan Lee", Role.ADJUSTER, False),
            ("investigator", "Sam Okafor", Role.INVESTIGATOR, True),
            ("supervisor", "Priya Natarajan", Role.SUPERVISOR, True),
        ]:
            u = User(
                email=f"{key}@example.com",
                full_name=name,
                role=role,
                is_demo=demo,
                can_login=demo,
                password_hash=hash_password("demo") if demo else None,
            )
            s.add(u)
            users[key] = u
        s.flush()
        emb = HashingEmbedder()
        for ch in load_chunks():
            s.add(
                GuidelineChunk(
                    doc_slug=ch.doc_slug,
                    doc_title=ch.doc_title,
                    section_path=ch.section_path,
                    text=ch.text,
                    retrievable=ch.retrievable,
                    embedding=emb.embed([ch.text])[0],
                    content_hash=ch.content_hash(emb.name),
                )
            )
        f = Factory(s)
        named = {
            "scored_high": f.claim(tier="high", percentile=98, embedding=[1, 0, 0, 0, 0]),
            "scored_medium": f.claim(tier="medium", percentile=85, embedding=[0.9, 0.1, 0, 0, 0]),
            "scored_low": f.claim(tier="low", percentile=30, embedding=[0, 1, 0, 0, 0]),
            "in_review_mine": f.claim(
                status=CaseStatus.IN_REVIEW, assignee=users["adjuster"], filed_days_ago=20
            ),
            "in_review_other": f.claim(status=CaseStatus.IN_REVIEW, assignee=users["adjuster2"]),
            "siu_unassigned": f.claim(
                tier="high", percentile=97, status=CaseStatus.REFERRED_TO_SIU
            ),
            "siu_mine": f.claim(
                tier="high",
                percentile=96,
                status=CaseStatus.REFERRED_TO_SIU,
                assignee=users["investigator"],
            ),
            "pending_mine": f.claim(
                status=CaseStatus.PENDING_INFO,
                previous=CaseStatus.IN_REVIEW,
                assignee=users["adjuster"],
            ),
        }
        decided = f.claim(
            tier="high",
            percentile=99,
            status=CaseStatus.DENIED_FRAUD,
            assignee=users["investigator"],
            embedding=[1, 0.05, 0, 0, 0],
            filed_days_ago=40,
        )
        s.add(
            Decision(
                claim_id=decided.id,
                case_id=s.scalars(select(Case.id).where(Case.claim_id == decided.id)).one(),
                outcome=DecisionOutcome.DENIED_FRAUD,
                reason="[Simulated] test",
                decided_by=users["investigator"].id,
                decided_at=dt.datetime.now(dt.UTC) - dt.timedelta(days=10),
                is_simulated=True,
            )
        )
        named["decided_fraud"] = decided
        future = f.claim(tier="low", filed_days_ago=-1)  # held back: filed tomorrow
        named["future_arrival"] = future
        policy_number = f.policy(
            policy_number="POL-12345678",
            start_date=dt.datetime.now(dt.UTC).date() - dt.timedelta(days=20),
            address_changed_on=dt.datetime.now(dt.UTC).date() - dt.timedelta(days=100),
        ).policy_number
        ids = {k: v.id for k, v in named.items()}
        world = World(
            users={k: v.id for k, v in users.items()}, claims=ids, policy_number=policy_number
        )
    with Session(create_engine(TRUTH)) as t, t.begin():
        for cid in ids.values():
            t.add(GroundTruth(claim_id=cid, fraud_found=True, dataset_row_id=CANARY_ROW_ID))
    yield world


@pytest.fixture
def client(world: World) -> TestClient:
    from triage_api.main import create_app

    return TestClient(create_app())
