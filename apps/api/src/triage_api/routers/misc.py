"""Policy lookup (filing), guideline passages (citations), model page, audit log."""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Any

import httpx
from claims_core.enums import Role
from claims_core.models import AuditLog, Claim, GuidelineChunk, Policy, User
from claims_core.scorer_client import model_summary
from claims_core.vehicles import describe_vehicle, price_phrase
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select

from triage_api.deps import DB, CurrentUser, require

router = APIRouter(tags=["reference"])


@router.get("/policies/lookup")
def policy_lookup(
    policy_number: str,
    db: DB,
    user: Annotated[User, Depends(require(Role.ADJUSTER, Role.SUPERVISOR))],
) -> dict[str, Any]:
    p = db.scalars(
        select(Policy).where(Policy.policy_number == policy_number.strip().upper())
    ).first()
    if p is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="No policy with that number")
    return {
        "policy_number": p.policy_number,
        "holder": p.claimant.full_name,
        "coverage": p.coverage,
        "vehicle": describe_vehicle(
            p.vehicle_make_display,
            p.vehicle_category,
            p.vehicle_age_band,
            p.vehicle_model,
        ),
        "vehicle_price": price_phrase(p.vehicle_price_band),
        "vehicle_category": p.vehicle_category,
        "vehicle_value": p.vehicle_value,
        "deductible": p.deductible,
        "start_date": p.start_date,
        "agent_type": p.agent_type,
    }


@router.get("/policies/examples")
def policy_examples(
    db: DB, user: Annotated[User, Depends(require(Role.ADJUSTER, Role.SUPERVISOR))]
) -> list[str]:
    """A few real policy numbers to try in the demo's file-a-claim form."""
    return list(db.scalars(select(Policy.policy_number).order_by(Policy.id.desc()).limit(3)))


@router.get("/guidelines/chunks/{chunk_id}")
def guideline_chunk(chunk_id: int, db: DB, user: CurrentUser) -> dict[str, Any]:
    c = db.get(GuidelineChunk, chunk_id)
    if c is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Passage not found")
    return {
        "id": c.id,
        "doc_title": c.doc_title,
        "section": c.section_path,
        "text": c.text,
        "retrievable": c.retrievable,
    }


@router.get("/model")
def model(db: DB, user: Annotated[User, Depends(require(Role.SUPERVISOR))]) -> dict[str, Any]:
    try:
        summary = model_summary()
        summary["scorer"] = "ok"
    except httpx.HTTPError:
        summary = {"scorer": "unavailable"}
    return summary


@router.get("/audit")
def audit(
    db: DB,
    user: Annotated[User, Depends(require(Role.SUPERVISOR))],
    claim_number: str | None = None,
    actor_id: int | None = None,
    action: str | None = None,
    since: dt.datetime | None = None,
    include_views: bool = True,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, Any]:
    q = (
        select(AuditLog, User.full_name, Claim.claim_number)
        .outerjoin(User, User.id == AuditLog.actor_id)
        .outerjoin(Claim, Claim.id == AuditLog.claim_id)
    )
    if claim_number:
        q = q.where(Claim.claim_number.ilike(f"%{claim_number.strip()}%"))
    if actor_id:
        q = q.where(AuditLog.actor_id == actor_id)
    if action:
        q = q.where(AuditLog.action == action)
    if since:
        q = q.where(AuditLog.at >= since)
    if not include_views:
        q = q.where(AuditLog.action != "claim.viewed")
    q = q.where(AuditLog.at <= func.now())
    total = db.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = db.execute(
        q.order_by(AuditLog.at.desc(), AuditLog.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "rows": [
            {
                "id": a.id,
                "at": a.at.isoformat(),
                "actor": name or a.actor_type.value,
                "actor_type": a.actor_type.value,
                "action": a.action,
                "claim_number": number,
                "claim_id": a.claim_id,
                "details": a.details,
                "simulated": a.is_simulated,
            }
            for a, name, number in rows
        ],
        "actions": sorted(db.scalars(select(AuditLog.action).distinct())),
    }
