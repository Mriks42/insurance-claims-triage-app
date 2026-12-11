"""Store a scorer result for a claim (used by the worker and the seed)."""

from __future__ import annotations

import datetime as dt
from typing import Any

from sqlalchemy import update
from sqlalchemy.orm import Session

from claims_core.audit import record
from claims_core.enums import ActorType, Tier
from claims_core.models import ClaimFeatures, Score

SLA_DAYS = {Tier.HIGH: 45, Tier.MEDIUM: 21, Tier.LOW: 14}


def store_score(
    session: Session, claim_id: int, result: dict[str, Any], *, at: dt.datetime | None = None
) -> Score:
    if not result.get("ok", False):
        raise ValueError(f"Cannot store a failed score for claim {claim_id}: {result.get('error')}")
    session.execute(
        update(Score)
        .where(Score.claim_id == claim_id, Score.is_current.is_(True))
        .values(is_current=False)
    )
    score = Score(
        claim_id=claim_id,
        model_version=result["model_version"],
        risk_score=float(result["risk_score"]),
        raw_score=float(result["raw_score"]),
        tier=Tier(result["tier"]),
        percentile=int(result["percentile"]),
        reason_codes=result["reasons"],
        tier_basis=result["tier_basis"],
        is_current=True,
    )
    if at is not None:
        score.scored_at = at
    session.add(score)
    features = session.get(ClaimFeatures, claim_id)
    if features is not None:
        features.embedding = result.get("feature_vector")
        features.model_version = result["model_version"]
    record(
        session,
        "score.created",
        claim_id=claim_id,
        actor_type=ActorType.SYSTEM,
        details={
            "tier": result["tier"],
            "percentile": result["percentile"],
            "model_version": result["model_version"],
            "tier_basis": result["tier_basis"],
        },
        at=at,
    )
    return score
