"""Team overview for supervisors, and the team list for assignment pickers.

Confirmed fraud rates come from people's decisions, never from ground truth.
"""

from __future__ import annotations

import datetime as dt
import statistics
from collections import Counter, defaultdict
from typing import Annotated, Any

from claims_core.enums import CLOSED_STATUSES, OPEN_STATUSES, CaseStatus, DecisionOutcome, Role
from claims_core.models import AuditLog, Case, Claim, Decision, Score, User
from fastapi import APIRouter, Depends
from sqlalchemy import and_, select

from triage_api import services as svc
from triage_api.deps import DB, CurrentUser, require
from triage_api.schemas import UserOut

router = APIRouter(prefix="/team", tags=["team"])


@router.get("/members", response_model=list[UserOut])
def members(db: DB, user: CurrentUser) -> list[UserOut]:
    return [
        UserOut.of(u)
        for u in db.scalars(
            select(User).where(User.is_active.is_(True)).order_by(User.role, User.full_name)
        )
    ]


@router.get("/overview")
def overview(db: DB, user: Annotated[User, Depends(require(Role.SUPERVISOR))]) -> dict[str, Any]:
    now = svc.utcnow()
    rows = db.execute(
        select(Claim, Case, Score.tier)
        .join(Case, Case.claim_id == Claim.id)
        .join(Score, and_(Score.claim_id == Claim.id, Score.is_current.is_(True)))
        .where(Claim.filed_at <= now)
    ).all()
    open_rows = [
        (c, cs, t)
        for c, cs, t in rows
        if cs.status in OPEN_STATUSES and cs.status != CaseStatus.NEW
    ]
    decided = [(c, cs, t) for c, cs, t in rows if cs.status in CLOSED_STATUSES]

    open_by_tier = Counter(t.value for _, _, t in open_rows)
    ageing: Counter[str] = Counter()
    for _, cs, _ in open_rows:
        d = svc.days_open(cs, now)
        ageing[
            "0–7 days"
            if d <= 7
            else "8–14 days"
            if d <= 14
            else "15–30 days"
            if d <= 30
            else "Over 30 days"
        ] += 1
    overdue = sum(svc.is_overdue(cs, now) for _, cs, _ in open_rows)

    days_to_decision: dict[str, list[float]] = defaultdict(list)
    for _, cs, t in decided:
        if cs.closed_at:
            days_to_decision[t.value].append((cs.closed_at - cs.opened_at).total_seconds() / 86400)
    all_days = [d for v in days_to_decision.values() for d in v]

    referred_ids = set(
        db.scalars(
            select(AuditLog.claim_id).where(
                AuditLog.action == "case.status_changed",
                AuditLog.details["to"].as_string() == CaseStatus.REFERRED_TO_SIU.value,
            )
        )
    )
    scored_ids = {c.id for c, _, _ in rows}
    decisions = db.execute(
        select(Decision.outcome, Score.tier, Decision.is_simulated).join(
            Score, and_(Score.claim_id == Decision.claim_id, Score.is_current.is_(True))
        )
    ).all()
    by_tier: dict[str, Counter[str]] = defaultdict(Counter)
    for outcome, tier, _ in decisions:
        by_tier[tier.value][outcome.value] += 1

    users = {u.id: u for u in db.scalars(select(User).where(User.is_active.is_(True)))}
    month_ago = now - dt.timedelta(days=30)
    workload: dict[int, dict[str, Any]] = {
        u.id: {
            "user": UserOut.of(u).model_dump(),
            "open": 0,
            "in_review": 0,
            "referred_to_siu": 0,
            "pending_info": 0,
            "overdue": 0,
            "decided_last_30_days": 0,
        }
        for u in users.values()
        if u.role != Role.SUPERVISOR
    }
    for _, cs, _ in open_rows:
        if cs.assignee_id in workload:
            w = workload[cs.assignee_id]
            w["open"] += 1
            if cs.status.value in w:
                w[cs.status.value] += 1
            w["overdue"] += svc.is_overdue(cs, now)
    for dec in db.scalars(select(Decision).where(Decision.decided_at >= month_ago)):
        if dec.decided_by in workload:
            workload[dec.decided_by]["decided_last_30_days"] += 1

    return {
        "as_of": now.isoformat(),
        "open_by_tier": {t: open_by_tier.get(t, 0) for t in ("high", "medium", "low")},
        "open_total": len(open_rows),
        "unassigned": sum(cs.assignee_id is None for _, cs, _ in open_rows),
        "ageing": {
            k: ageing.get(k, 0) for k in ("0–7 days", "8–14 days", "15–30 days", "Over 30 days")
        },
        "overdue": overdue,
        "median_days_to_decision": {
            "all": round(statistics.median(all_days), 1) if all_days else None,
            **{t: round(statistics.median(v), 1) for t, v in days_to_decision.items() if v},
        },
        "siu_referral_rate": round(len(referred_ids & scored_ids) / max(1, len(scored_ids)), 4),
        "confirmed_fraud_rate_by_tier": {
            t: {
                "decided": sum(by_tier[t].values()),
                "denied_fraud": by_tier[t][DecisionOutcome.DENIED_FRAUD.value],
                "rate": round(
                    by_tier[t][DecisionOutcome.DENIED_FRAUD.value]
                    / max(1, sum(by_tier[t].values())),
                    4,
                ),
            }
            for t in ("high", "medium", "low")
        },
        "decisions": {
            "total": len(decisions),
            "simulated": sum(1 for _, _, sim in decisions if sim),
            "by_outcome": dict(Counter(o.value for o, _, _ in decisions)),
        },
        "workload": sorted(workload.values(), key=lambda w: (-w["open"], w["user"]["name"])),
        "recent_decisions": recent_decisions(db),
    }


def recent_decisions(db: DB, limit: int = 8) -> list[dict[str, Any]]:
    rows = db.execute(
        select(Decision, Claim.claim_number, User.full_name, Score.tier)
        .join(Claim, Claim.id == Decision.claim_id)
        .join(User, User.id == Decision.decided_by)
        .outerjoin(Score, and_(Score.claim_id == Decision.claim_id, Score.is_current.is_(True)))
        .order_by(Decision.decided_at.desc(), Decision.id.desc())
        .limit(limit)
    ).all()
    return [
        {
            "claim_id": d.claim_id,
            "claim_number": number,
            "outcome": d.outcome.value,
            "tier": tier.value if tier else None,
            "decided_by": name,
            "decided_at": d.decided_at.isoformat(),
            "simulated": d.is_simulated,
        }
        for d, number, name, tier in rows
    ]
