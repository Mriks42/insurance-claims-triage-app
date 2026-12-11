"""Worker jobs against the test database: guideline embeddings, scoring, briefs."""

from __future__ import annotations

from typing import Any

import pytest
from claims_core.briefs import (
    BriefInput,
    Passage,
    build_user_prompt,
    template_brief,
    validate_citations,
)
from claims_core.models import Brief, Case, GuidelineChunk, Job, Score
from claims_core.settings import get_settings
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session
from triage_worker import main as worker

CANARY = "987654321"


def owner_session() -> Session:
    return Session(create_engine(get_settings().owner_database_url or ""))


def test_guideline_sync_is_incremental_and_skips_demographics(world: Any) -> None:
    with owner_session() as s, s.begin():
        s.execute(GuidelineChunk.__table__.delete())
    with owner_session() as s, s.begin():
        assert worker.sync_guidelines(s) > 20
    with owner_session() as s, s.begin():
        assert worker.sync_guidelines(s) == 0  # nothing changed, nothing re-embedded
    with owner_session() as s:
        hidden = s.scalars(
            select(GuidelineChunk).where(GuidelineChunk.retrievable.is_(False))
        ).all()
        assert hidden and all("Demographic" in c.section_path for c in hidden)


def test_score_claim_stores_score_and_queues_brief(
    world: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cid = world.claims["scored_low"]

    def fake_score(claims: Any, **_: Any) -> dict[str, Any]:
        return {
            "model_version": "test",
            "tier_basis": "deployment_reference",
            "results": [
                {
                    "id": cid,
                    "ok": True,
                    "risk_score": 0.4,
                    "raw_score": 1.2,
                    "tier": "high",
                    "percentile": 97,
                    "reasons": [
                        {
                            "feature": "Fault",
                            "value": "Policy Holder",
                            "sentence": "Policyholder was at fault",
                            "contribution": 0.9,
                        }
                    ],
                    "model_version": "test",
                    "tier_basis": "deployment_reference",
                    "feature_vector": [0.0] * 5,
                }
            ],
        }

    monkeypatch.setattr(worker, "score_claims", fake_score)
    with owner_session() as s, s.begin():
        worker.handle_score_claim(s, {"claim_id": cid})
    with owner_session() as s:
        current = s.scalars(
            select(Score).where(Score.claim_id == cid, Score.is_current.is_(True))
        ).all()
        assert len(current) == 1 and current[0].tier.value == "high"
        assert s.scalar(select(func.count(Job.id)).where(Job.type == "generate_brief")) == 1


def test_generate_brief_uses_template_without_llm_and_cites_real_passages(world: Any) -> None:
    cid = world.claims["scored_high"]
    with owner_session() as s, s.begin():
        worker.handle_generate_brief(s, {"claim_id": cid})
    with owner_session() as s:
        brief = s.scalars(select(Brief).where(Brief.claim_id == cid)).one()
        assert brief.generated_by == "template:provider"
        assert "**Summary**" in brief.text_md and "$4,200" in brief.text_md
        ids = {p["chunk_id"] for p in brief.cited_passages}
        assert ids and all(s.get(GuidelineChunk, i).retrievable for i in ids)  # type: ignore[union-attr]


def test_brief_input_never_carries_identity_demographics_or_labels(world: Any) -> None:
    allowed = set(BriefInput.model_fields)
    for banned in (
        "claimant_name",
        "email",
        "phone",
        "age",
        "date_of_birth",
        "sex",
        "marital_status",
        "fraud_found",
    ):
        assert banned not in allowed
    with owner_session() as s:
        b = worker.build_brief_input(s, world.claims["scored_high"])
    assert b is not None
    prompt = build_user_prompt(b)
    assert "Test Claimant" not in prompt and CANARY not in prompt and "@example.com" not in prompt


def test_brief_waits_for_a_score(world: Any) -> None:
    with owner_session() as s, s.begin():
        s.execute(Score.__table__.delete().where(Score.claim_id == world.claims["scored_medium"]))
    with owner_session() as s, pytest.raises(RuntimeError, match="isn't scored"):
        worker.handle_generate_brief(s, {"claim_id": world.claims["scored_medium"]})


def test_citation_validation_drops_unknown_markers() -> None:
    passages = [Passage(marker="G1", chunk_id=7, doc_title="Doc", section="1.1 X", text="t")]
    text, cited, dropped = validate_citations(
        "At fault with no report [G1]. Also [G9] and [G1].", passages
    )
    assert "[G9]" not in text and dropped == ["G9"] and [c["chunk_id"] for c in cited] == [7]


def test_template_brief_is_deterministic() -> None:
    b = BriefInput(
        claim_number="C1",
        tier="high",
        percentile=97,
        reasons=["Policyholder was at fault"],
        claim_amount=4200,
        coverage="All Perils",
        vehicle="2019 Honda Accord (sedan)",
        accident_area="Urban",
        fault="policy_holder",
        police_report_filed=False,
        witness_present=False,
        description="d",
        facts=["f"],
        red_flags=["r"],
        passages=[Passage(marker="G1", chunk_id=1, doc_title="D", section="1.1", text="t")],
    )
    assert template_brief(b) == template_brief(b)
    assert "Ask whether the accident was reported to the police" in template_brief(b)[0]


def test_case_status_unchanged_by_brief(world: Any) -> None:
    with owner_session() as s, s.begin():
        worker.handle_generate_brief(s, {"claim_id": world.claims["siu_mine"]})
    with owner_session() as s:
        case = s.scalars(select(Case).where(Case.claim_id == world.claims["siu_mine"])).one()
        assert case.status.value == "referred_to_siu"


def test_brief_waits_for_guideline_passages(world: Any) -> None:
    with owner_session() as s, s.begin():
        s.execute(GuidelineChunk.__table__.delete())
    with owner_session() as s, pytest.raises(RuntimeError, match="Guideline passages"):
        worker.handle_generate_brief(s, {"claim_id": world.claims["scored_high"]})
