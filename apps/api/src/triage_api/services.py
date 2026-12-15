"""Claims queue, workspace payload, lifecycle actions and claim filing."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

from claims_core import jobs
from claims_core.audit import record
from claims_core.enums import (
    CLOSED_STATUSES,
    OPEN_STATUSES,
    ActorType,
    CaseStatus,
    ClaimSource,
    DecisionOutcome,
    Fault,
    Role,
    TaskStatus,
    TaskType,
    Tier,
)
from claims_core.intake import model_inputs
from claims_core.lifecycle import (
    Action,
    LifecycleError,
    WrongState,
    allowed_actions,
    check,
    in_siu_lane,
)
from claims_core.models import (
    AuditLog,
    Case,
    Claim,
    Claimant,
    ClaimFeatures,
    Decision,
    Policy,
    Score,
    Task,
    User,
)
from claims_core.vehicles import describe_vehicle, price_phrase
from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session, aliased

from triage_api.schemas import (
    CaseOut,
    ClaimDetail,
    DecisionOut,
    FileClaimIn,
    PersonRef,
    QueuePage,
    QueueRow,
    RiskOut,
    TaskOut,
    TimelineItem,
)

ACTION_LABELS = {
    "claim.filed": "Claim filed",
    "score.created": "Risk scored",
    "case.assigned": "Assigned",
    "case.status_changed": "Status changed",
    "decision.created": "Decision recorded",
    "note.added": "Note added",
    "brief.generated": "Brief written",
    "task.created": "Task created",
    "attachment.added": "Attachment added",
}
STATUS_LABELS = {
    "new": "New",
    "scored": "Scored",
    "in_review": "In review",
    "referred_to_siu": "Referred to SIU",
    "pending_info": "Waiting for information",
    "approved": "Approved",
    "denied_fraud": "Denied as fraud",
    "closed_insufficient_info": "Closed: insufficient information",
}
SORTS = {"risk", "filed_at", "amount", "days_open", "claim_number"}


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def person(u: User | None) -> PersonRef | None:
    return None if u is None else PersonRef(id=u.id, name=u.full_name, role=u.role.value)


def days_open(c: Case, now: dt.datetime) -> int:
    end = c.closed_at or now
    paused = c.paused_seconds + ((now - c.paused_at).total_seconds() if c.paused_at else 0)
    return max(0, int(((end - c.opened_at).total_seconds() - paused) // 86400))


def is_overdue(c: Case, now: dt.datetime) -> bool:
    if c.status not in OPEN_STATUSES or c.sla_due_at is None or c.status == CaseStatus.PENDING_INFO:
        return False
    return now > c.sla_due_at + dt.timedelta(seconds=c.paused_seconds)


# --- queue ------------------------------------------------------------------------------------------
def default_view(user: User) -> str:
    return {Role.ADJUSTER: "adjuster", Role.INVESTIGATOR: "siu", Role.SUPERVISOR: "open"}[user.role]


def queue(
    db: Session,
    user: User,
    *,
    view: str | None,
    tiers: list[str],
    statuses: list[str],
    assigned: str,
    overdue: bool,
    q: str | None,
    sort: str,
    direction: str,
    page: int,
    page_size: int,
) -> QueuePage:
    now = utcnow()
    view = view or default_view(user)
    score = aliased(Score)
    assignee = aliased(User)
    siu_lane = or_(
        Case.status == CaseStatus.REFERRED_TO_SIU,
        and_(
            Case.status == CaseStatus.PENDING_INFO,
            Case.previous_status == CaseStatus.REFERRED_TO_SIU,
        ),
    )
    stmt = (
        select(Claim, Case, score, Claimant.full_name, assignee)
        .join(Case, Case.claim_id == Claim.id)
        .join(Claimant, Claimant.id == Claim.claimant_id)
        .outerjoin(score, and_(score.claim_id == Claim.id, score.is_current.is_(True)))
        .outerjoin(assignee, assignee.id == Case.assignee_id)
        .where(Claim.filed_at <= now, Case.status != CaseStatus.NEW)
    )
    if view == "adjuster":
        stmt = stmt.where(
            Case.status.in_(OPEN_STATUSES),
            ~siu_lane,
            or_(Case.assignee_id.is_(None), Case.assignee_id == user.id),
        )
    elif view == "siu":
        stmt = stmt.where(siu_lane, or_(Case.assignee_id.is_(None), Case.assignee_id == user.id))
    elif view == "open":
        stmt = stmt.where(Case.status.in_(OPEN_STATUSES))
    elif view == "decided":
        stmt = stmt.where(~Case.status.in_(OPEN_STATUSES))
    # "all": no extra filter
    if tiers:
        stmt = stmt.where(score.tier.in_(tiers))
    if statuses:
        stmt = stmt.where(Case.status.in_(statuses))
    if assigned == "me":
        stmt = stmt.where(Case.assignee_id == user.id)
    elif assigned == "unassigned":
        stmt = stmt.where(Case.assignee_id.is_(None))
    if overdue:
        stmt = stmt.where(
            Case.status.in_([CaseStatus.SCORED, CaseStatus.IN_REVIEW, CaseStatus.REFERRED_TO_SIU]),
            Case.sla_due_at + func.make_interval(0, 0, 0, 0, 0, 0, Case.paused_seconds) < now,
        )
    if q:
        like = f"%{q.strip()}%"
        stmt = stmt.join(Policy, Policy.id == Claim.policy_id).where(
            or_(
                Claim.claim_number.ilike(like),
                Claimant.full_name.ilike(like),
                Policy.policy_number.ilike(like),
            )
        )
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    order = {
        "risk": score.raw_score,
        "filed_at": Claim.filed_at,
        "amount": Claim.claim_amount,
        "days_open": Case.opened_at,
        "claim_number": Claim.claim_number,
    }[sort if sort in SORTS else "risk"]
    descending = direction == "desc"
    if sort == "days_open":  # older opened_at = more days open
        descending = not descending
    stmt = stmt.order_by(
        order.desc().nullslast() if descending else order.asc().nullsfirst(), Claim.id
    )
    stmt = stmt.offset((page - 1) * page_size).limit(page_size)
    rows = []
    for claim, c, s, claimant_name, a in db.execute(stmt).all():
        rows.append(
            QueueRow(
                id=claim.id,
                claim_number=claim.claim_number,
                claimant_name=claimant_name,
                filed_at=claim.filed_at,
                claim_amount=float(claim.claim_amount),
                tier=s.tier.value if s else None,
                percentile=s.percentile if s else None,
                top_reason=(s.reason_codes[0]["sentence"] if s and s.reason_codes else None),
                reasons=[r["sentence"] for r in (s.reason_codes[:2] if s else [])],
                status=c.status.value,
                assignee=person(a),
                days_open=days_open(c, now),
                overdue=is_overdue(c, now),
                source=claim.source.value,
            )
        )
    return QueuePage(total=total, page=page, page_size=page_size, view=view, rows=rows)


# --- workspace ----------------------------------------------------------------------------------------
def load_claim(db: Session, claim_id: int, *, lock: bool = False) -> tuple[Claim, Case]:
    claim = db.get(Claim, claim_id)
    if claim is None or claim.filed_at > utcnow():
        raise LookupError("Claim not found")
    q = select(Case).where(Case.claim_id == claim_id)
    if lock:
        q = q.with_for_update()
    return claim, db.scalars(q).one()


def current_score(db: Session, claim_id: int) -> Score | None:
    return db.scalars(
        select(Score).where(Score.claim_id == claim_id, Score.is_current.is_(True))
    ).first()


def timeline(db: Session, claim_id: int, include_views: bool = False) -> list[TimelineItem]:
    q = (
        select(AuditLog, User)
        .outerjoin(User, User.id == AuditLog.actor_id)
        .where(AuditLog.claim_id == claim_id)
    )
    if not include_views:
        q = q.where(AuditLog.action != "claim.viewed")
    items = []
    for a, u in db.execute(q.order_by(AuditLog.at, AuditLog.id)).all():
        label = ACTION_LABELS.get(a.action, a.action.replace(".", " ").capitalize())
        d = a.details or {}
        if (
            not include_views
            and a.action == "case.status_changed"
            and d.get("to") in CLOSED_STATUSES
        ):
            continue  # the decision entry says it; the activity log keeps both
        if a.action == "case.status_changed" and "to" in d:
            label = f"{STATUS_LABELS.get(d.get('from', ''), d.get('from'))} → {STATUS_LABELS.get(d['to'], d['to'])}"
        elif a.action == "score.created":
            label = f"Risk scored: {d.get('tier', '').capitalize()}, higher than {d.get('percentile')}% of claims"
        elif a.action == "decision.created":
            label = f"Decision: {STATUS_LABELS.get(d.get('outcome', ''), d.get('outcome'))}"
        elif a.action == "case.assigned" and d.get("to"):
            to = db.get(User, d["to"])
            label = f"Assigned to {to.full_name}" if to else "Assigned"
        elif a.action == "claim.viewed":
            label = "Viewed"
        items.append(
            TimelineItem(
                at=a.at,
                action=a.action,
                label=label,
                actor=u.full_name if u else None,
                simulated=a.is_simulated,
            )
        )
    return items


VIEW_WINDOW = dt.timedelta(minutes=10)


def _viewed_recently(db: Session, user: User, claim_id: int, now: dt.datetime) -> bool:
    """One audit entry per person per claim per sitting: an open tab refetches every 30 seconds."""
    last = db.scalar(
        select(func.max(AuditLog.at)).where(
            AuditLog.claim_id == claim_id,
            AuditLog.actor_id == user.id,
            AuditLog.action == "claim.viewed",
        )
    )
    return last is not None and now - last < VIEW_WINDOW


def claim_detail(db: Session, user: User, claim_id: int, *, log_view: bool = True) -> ClaimDetail:
    claim, c = load_claim(db, claim_id)
    s = current_score(db, claim_id)
    policy, claimant = claim.policy, claim.claimant
    d = db.scalars(
        select(Decision).where(Decision.claim_id == claim_id).order_by(Decision.decided_at.desc())
    ).first()
    now = utcnow()
    if log_view and not _viewed_recently(db, user, claim_id, now):
        record(db, "claim.viewed", claim_id=claim_id, actor_id=user.id)
    tasks = db.scalars(
        select(Task).where(Task.claim_id == claim_id).order_by(Task.created_at.desc())
    ).all()
    return ClaimDetail(
        id=claim.id,
        claim_number=claim.claim_number,
        source=claim.source.value,
        filed_at=claim.filed_at,
        accident_date=claim.accident_date,
        accident_location=f"{claim.accident_city}, {claim.accident_state}",
        accident_area=claim.accident_area,
        fault=claim.fault.value,
        fault_provisional=claim.fault_provisional,
        police_report_filed=claim.police_report_filed,
        witness_present=claim.witness_present,
        injuries_reported=claim.injuries_reported,
        claim_amount=float(claim.claim_amount),
        description=claim.description,
        claimant={
            "name": claimant.full_name,
            "email": claimant.email,
            "phone": claimant.phone,
            "address": f"{claimant.address_line1}, {claimant.city}, {claimant.state} {claimant.postal_code}",
        },
        policy={
            "policy_number": policy.policy_number,
            "coverage": policy.coverage,
            "vehicle": describe_vehicle(
                policy.vehicle_make_display,
                policy.vehicle_category,
                policy.vehicle_age_band,
                policy.vehicle_model,
            ),
            "vehicle_price": price_phrase(policy.vehicle_price_band),
            "vehicle_category": policy.vehicle_category,
            "vehicle_value": policy.vehicle_value,
            "deductible": policy.deductible,
            "start_date": policy.start_date,
            "agent_type": policy.agent_type,
            "number_of_cars": policy.number_of_cars,
        },
        case=CaseOut(
            status=c.status.value,
            previous_status=c.previous_status.value if c.previous_status else None,
            assignee=person(c.assignee),
            priority=c.priority,
            opened_at=c.opened_at,
            closed_at=c.closed_at,
            sla_due_at=c.sla_due_at,
            days_open=days_open(c, now),
            overdue=is_overdue(c, now),
            version=c.version,
        ),
        risk=None
        if s is None
        else RiskOut(
            tier=s.tier.value,
            percentile=s.percentile,
            reasons=[r["sentence"] for r in s.reason_codes],
            model_version=s.model_version,
            scored_at=s.scored_at,
        ),
        decision=None
        if d is None
        else DecisionOut(
            outcome=d.outcome.value,
            reason=d.reason,
            decided_by=person(db.get(User, d.decided_by)),  # type: ignore[arg-type]
            decided_at=d.decided_at,
            simulated=d.is_simulated,
        ),
        allowed_actions=allowed_actions(user, c, s.tier if s else None),
        timeline=timeline(db, claim_id),
        tasks=[
            TaskOut(
                id=t.id, type=t.type.value, title=t.title, status=t.status.value, due_at=t.due_at
            )
            for t in tasks
        ],
        seeded=claim.is_seeded,
    )


# --- actions --------------------------------------------------------------------------------------------
class VersionConflict(LifecycleError):
    status_code = 409


class NeedsConfirmation(LifecycleError):
    status_code = 409


def _status(db: Session, c: Case, to: CaseStatus, user: User, reason: str | None = None) -> None:
    record(
        db,
        "case.status_changed",
        claim_id=c.claim_id,
        actor_id=user.id,
        details={"from": c.status.value, "to": to.value, **({"reason": reason} if reason else {})},
    )
    c.status = to


def _prepare(
    db: Session, user: User, claim_id: int, action: Action, version: int | None
) -> tuple[Claim, Case, Score | None]:
    claim, c = load_claim(db, claim_id, lock=True)
    if version is not None and version != c.version:
        raise VersionConflict("Someone else changed this claim; reload to see the latest")
    s = current_score(db, claim_id)
    check(user, c, action, s.tier if s else None)
    return claim, c, s


def assign(db: Session, user: User, claim_id: int, assignee_id: int, version: int | None) -> None:
    _, c, _ = _prepare(db, user, claim_id, Action.ASSIGN, version)
    target = db.get(User, assignee_id)
    if target is None or not target.is_active:
        raise WrongState("That person isn't on the team")
    if user.role != Role.SUPERVISOR and target.id != user.id:
        raise WrongState("You can only assign claims to yourself")
    needed = Role.INVESTIGATOR if in_siu_lane(c) else Role.ADJUSTER
    if target.role != needed:
        raise WrongState(
            f"This claim needs {'an SIU investigator' if needed == Role.INVESTIGATOR else 'an adjuster'}"
        )
    record(
        db,
        "case.assigned",
        claim_id=claim_id,
        actor_id=user.id,
        details={"from": c.assignee_id, "to": target.id},
    )
    c.assignee_id = target.id
    if c.status == CaseStatus.SCORED and target.role == Role.ADJUSTER:
        _status(db, c, CaseStatus.IN_REVIEW, user)


def refer_to_siu(db: Session, user: User, claim_id: int, reason: str, version: int | None) -> None:
    _, c, _ = _prepare(db, user, claim_id, Action.REFER_TO_SIU, version)
    _status(db, c, CaseStatus.REFERRED_TO_SIU, user, reason)
    c.assignee_id = None  # goes to the SIU queue


def request_info(
    db: Session, user: User, claim_id: int, reason: str, due_days: int, version: int | None
) -> None:
    _, c, _ = _prepare(db, user, claim_id, Action.REQUEST_INFO, version)
    now = utcnow()
    c.previous_status = c.status
    _status(db, c, CaseStatus.PENDING_INFO, user, reason)
    c.paused_at = now
    db.add(
        Task(
            claim_id=claim_id,
            type=TaskType.REQUEST_INFO,
            title=reason[:200],
            due_at=now + dt.timedelta(days=due_days),
            status=TaskStatus.OPEN,
            assignee_id=user.id,
            created_by=user.id,
        )
    )
    record(
        db, "task.created", claim_id=claim_id, actor_id=user.id, details={"type": "request_info"}
    )


def resume(db: Session, user: User, claim_id: int, version: int | None) -> None:
    _, c, _ = _prepare(db, user, claim_id, Action.RESUME, version)
    now = utcnow()
    if c.paused_at:
        c.paused_seconds += int((now - c.paused_at).total_seconds())
    back = c.previous_status or CaseStatus.IN_REVIEW
    _status(db, c, back, user)
    c.paused_at, c.previous_status = None, None
    for t in db.scalars(
        select(Task).where(
            Task.claim_id == claim_id,
            Task.type == TaskType.REQUEST_INFO,
            Task.status == TaskStatus.OPEN,
        )
    ):
        t.status, t.completed_at = TaskStatus.DONE, now


DECISION_ACTIONS = {
    "approved": Action.APPROVE,
    "denied_fraud": Action.DENY_FRAUD,
    "closed_insufficient_info": Action.CLOSE_INSUFFICIENT,
}


def decide(
    db: Session,
    user: User,
    claim_id: int,
    outcome: str,
    reason: str,
    confirm_high_risk: bool,
    version: int | None,
) -> None:
    _, c, s = _prepare(db, user, claim_id, DECISION_ACTIONS[outcome], version)
    if (
        outcome == "approved"
        and s is not None
        and s.tier == Tier.HIGH
        and user.role == Role.ADJUSTER
        and not confirm_high_risk
    ):
        raise NeedsConfirmation(
            "This is a High-tier claim. Confirm that you want to approve it without an SIU review."
        )
    now = utcnow()
    if c.assignee_id is None:
        c.assignee_id = user.id
    db.add(
        Decision(
            claim_id=claim_id,
            case_id=c.id,
            outcome=DecisionOutcome(outcome),
            reason=reason.strip(),
            decided_by=user.id,
            decided_at=now,
            is_simulated=False,
        )
    )
    record(
        db,
        "decision.created",
        claim_id=claim_id,
        actor_id=user.id,
        details={
            "outcome": outcome,
            **({"high_risk_confirmed": True} if confirm_high_risk else {}),
        },
    )
    if c.paused_at:
        c.paused_seconds += int((now - c.paused_at).total_seconds())
        c.paused_at = None
    _status(db, c, CaseStatus(outcome), user, reason.strip())
    c.closed_at = now
    for t in db.scalars(
        select(Task).where(Task.claim_id == claim_id, Task.status == TaskStatus.OPEN)
    ):
        t.status, t.completed_at = TaskStatus.CANCELLED, now


# --- filing --------------------------------------------------------------------------------------------
FAULT = {"me": Fault.POLICY_HOLDER, "other_driver": Fault.THIRD_PARTY, "not_sure": Fault.UNKNOWN}


def file_claim(db: Session, body: FileClaimIn, actor_id: int | None) -> Claim:
    policy = db.scalars(
        select(Policy).where(Policy.policy_number == body.policy_number.strip().upper())
    ).first()
    if policy is None:
        raise LookupError("No policy with that number")
    now = utcnow()
    if body.accident_date > now.date():
        raise WrongState("The accident date can't be in the future")
    fault = FAULT[body.fault]
    earlier = db.scalar(select(func.count(Claim.id)).where(Claim.policy_id == policy.id)) or 0
    features, sources = model_inputs(
        policy,
        accident_date=body.accident_date,
        filed_at=now,
        accident_area=body.accident_area,
        fault=fault,
        police_report_filed=body.police_report_filed,
        witness_present=body.witness_present,
        earlier_claims_on_policy=earlier,
    )
    amount = body.claim_amount if body.claim_amount is not None else 0.0
    claim = Claim(
        claim_number="pending",
        claimant_id=policy.claimant_id,
        policy_id=policy.id,
        source=ClaimSource(body.source),
        accident_date=body.accident_date,
        filed_at=now,
        accident_city=body.accident_city.strip(),
        accident_state=body.accident_state.upper(),
        accident_area=body.accident_area.capitalize(),
        description=body.description.strip(),
        description_generated_by="claimant",
        fault=fault,
        fault_provisional=fault == Fault.UNKNOWN,
        police_report_filed=body.police_report_filed,
        witness_present=body.witness_present,
        injuries_reported=body.injuries_reported,
        claim_amount=Decimal(str(round(amount, 2))),
        is_seeded=False,
    )
    db.add(claim)
    db.flush()
    claim.claim_number = f"CLM-{now.year}-{4000 + claim.id:06d}"
    db.add(ClaimFeatures(claim_id=claim.id, features=features, feature_sources=sources))
    db.add(Case(claim_id=claim.id, status=CaseStatus.NEW, opened_at=now, priority=3))
    record(
        db,
        "claim.filed",
        claim_id=claim.id,
        actor_id=actor_id,
        actor_type=ActorType.SYSTEM if actor_id is None else ActorType.USER,
        details={"source": body.source},
    )
    jobs.enqueue(db, "score_claim", {"claim_id": claim.id}, priority=jobs.PRIORITY_INTERACTIVE)
    return claim
