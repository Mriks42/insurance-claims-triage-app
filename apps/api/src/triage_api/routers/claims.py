"""Claims: queue, workspace, facts panel, brief, activity, notes, lifecycle actions, filing."""

from __future__ import annotations

from typing import Annotated, Any

from claims_core import jobs
from claims_core.audit import record
from claims_core.enums import ActorType, AttachmentType, JobStatus, Role, TaskStatus, TaskType
from claims_core.facts import facts_panel
from claims_core.models import Attachment, AuditLog, Brief, Job, Note, Task, User
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select

from triage_api import services as svc
from triage_api.deps import DB, CurrentUser, IntakeActor, intake_actor, require
from triage_api.schemas import (
    ActionIn,
    AssignIn,
    AttachmentIn,
    ClaimDetail,
    DecisionIn,
    FileClaimIn,
    FiledClaimOut,
    NoteIn,
    QueuePage,
    ReferIn,
    RequestInfoIn,
    TaskIn,
)

router = APIRouter(prefix="/claims", tags=["claims"])


def _not_found(exc: LookupError) -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc) or "Claim not found")


@router.get("", response_model=QueuePage)
def list_claims(
    db: DB,
    user: CurrentUser,
    view: Annotated[str | None, Query(pattern="^(adjuster|siu|open|decided|all)$")] = None,
    tier: Annotated[list[str], Query()] = [],  # noqa: B006 - FastAPI query lists
    claim_status: Annotated[list[str], Query(alias="status")] = [],  # noqa: B006
    assigned: Annotated[str, Query(pattern="^(me|unassigned|any)$")] = "any",
    overdue: bool = False,
    q: str | None = None,
    sort: str = "risk",
    direction: Annotated[str, Query(pattern="^(asc|desc)$")] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 25,
) -> QueuePage:
    return svc.queue(
        db,
        user,
        view=view,
        tiers=tier,
        statuses=claim_status,
        assigned=assigned,
        overdue=overdue,
        q=q,
        sort=sort,
        direction=direction,
        page=page,
        page_size=page_size,
    )


@router.post("", response_model=FiledClaimOut, status_code=status.HTTP_201_CREATED)
def file_claim(
    body: FileClaimIn, db: DB, actor: Annotated[IntakeActor, Depends(intake_actor)]
) -> FiledClaimOut:
    if actor.service and body.source == "web":
        body = body.model_copy(update={"source": "phone"})
    try:
        claim = svc.file_claim(db, body, actor.user.id if actor.user else None)
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return FiledClaimOut(id=claim.id, claim_number=claim.claim_number, status="new")


@router.get("/{claim_id}", response_model=ClaimDetail)
def get_claim(claim_id: int, db: DB, user: CurrentUser) -> ClaimDetail:
    try:
        return svc.claim_detail(db, user, claim_id)
    except LookupError as exc:
        raise _not_found(exc) from exc


@router.get("/{claim_id}/facts")
def get_facts(claim_id: int, db: DB, user: CurrentUser) -> dict[str, Any]:
    try:
        svc.load_claim(db, claim_id)
        return facts_panel(db, claim_id)
    except LookupError as exc:
        raise _not_found(exc) from exc


def _pending_brief_job(db: DB, claim_id: int) -> Job | None:
    return db.scalars(
        select(Job).where(
            Job.type == "generate_brief",
            Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]),
            Job.payload["claim_id"].as_integer() == claim_id,
        )
    ).first()


def _request_brief(db: DB, claim_id: int) -> None:
    """Someone is waiting for this brief: queue it, or move a queued one ahead of the backlog."""
    job = _pending_brief_job(db, claim_id)
    if job is None:
        if svc.current_score(db, claim_id) is not None:
            jobs.enqueue(
                db, "generate_brief", {"claim_id": claim_id}, priority=jobs.PRIORITY_INTERACTIVE
            )
    elif job.status == JobStatus.QUEUED and job.priority < jobs.PRIORITY_INTERACTIVE:
        job.priority = jobs.PRIORITY_INTERACTIVE


@router.get("/{claim_id}/brief")
def get_brief(claim_id: int, db: DB, user: CurrentUser) -> dict[str, Any]:
    try:
        svc.load_claim(db, claim_id)
    except LookupError as exc:
        raise _not_found(exc) from exc
    brief = db.scalars(
        select(Brief).where(Brief.claim_id == claim_id).order_by(Brief.created_at.desc())
    ).first()
    if brief is None:
        _request_brief(db, claim_id)  # past claims get one on demand; queued ones move up
        return {"status": "pending"}
    return {
        "status": "ready",
        "text_md": brief.text_md,
        "cited_passages": brief.cited_passages,
        "generated_by": brief.generated_by,
        "written_by": "Claude"
        if not brief.generated_by.startswith("template")
        else "Template (no LLM)",
        "created_at": brief.created_at.isoformat(),
        "regenerating": _pending_brief_job(db, claim_id) is not None,
    }


@router.post("/{claim_id}/brief/regenerate", status_code=status.HTTP_202_ACCEPTED)
def regenerate_brief(
    claim_id: int, db: DB, user: Annotated[User, Depends(require(Role.ADJUSTER, Role.INVESTIGATOR))]
) -> dict[str, str]:
    try:
        svc.load_claim(db, claim_id)
    except LookupError as exc:
        raise _not_found(exc) from exc
    _request_brief(db, claim_id)
    record(db, "brief.requested", claim_id=claim_id, actor_id=user.id)
    return {"status": "queued"}


@router.get("/{claim_id}/activity")
def activity(claim_id: int, db: DB, user: CurrentUser) -> dict[str, Any]:
    try:
        svc.load_claim(db, claim_id)
    except LookupError as exc:
        raise _not_found(exc) from exc
    notes = db.execute(
        select(Note, User)
        .join(User, User.id == Note.author_id)
        .where(Note.claim_id == claim_id)
        .order_by(Note.created_at.desc())
    ).all()
    return {
        "notes": [
            {
                "id": n.id,
                "body": n.body,
                "author": u.full_name,
                "created_at": n.created_at.isoformat(),
                "simulated": n.is_simulated,
            }
            for n, u in notes
        ],
        "events": [
            i.model_dump(mode="json")
            for i in reversed(svc.timeline(db, claim_id, include_views=True))
        ],
    }


@router.post("/{claim_id}/notes", status_code=status.HTTP_201_CREATED)
def add_note(claim_id: int, body: NoteIn, db: DB, user: CurrentUser) -> dict[str, Any]:
    try:
        svc.load_claim(db, claim_id)
    except LookupError as exc:
        raise _not_found(exc) from exc
    note = Note(claim_id=claim_id, author_id=user.id, body=body.body.strip())
    db.add(note)
    db.flush()
    record(db, "note.added", claim_id=claim_id, actor_id=user.id, details={"note_id": note.id})
    return {"id": note.id}


# --- lifecycle actions -----------------------------------------------------------------------------------
def _run(db: DB, user: User, claim_id: int, fn: Any, *args: Any) -> ClaimDetail:
    try:
        fn(db, user, claim_id, *args)
        db.flush()
        return svc.claim_detail(db, user, claim_id, log_view=False)
    except LookupError as exc:
        raise _not_found(exc) from exc
    except svc.LifecycleError as exc:
        raise HTTPException(exc.status_code, detail=str(exc)) from exc


@router.post("/{claim_id}/assign", response_model=ClaimDetail)
def assign(claim_id: int, body: AssignIn, db: DB, user: CurrentUser) -> ClaimDetail:
    return _run(db, user, claim_id, svc.assign, body.assignee_id, body.version)


@router.post("/{claim_id}/refer-to-siu", response_model=ClaimDetail)
def refer(claim_id: int, body: ReferIn, db: DB, user: CurrentUser) -> ClaimDetail:
    return _run(db, user, claim_id, svc.refer_to_siu, body.reason, body.version)


@router.post("/{claim_id}/request-info", response_model=ClaimDetail)
def request_info(claim_id: int, body: RequestInfoIn, db: DB, user: CurrentUser) -> ClaimDetail:
    return _run(db, user, claim_id, svc.request_info, body.reason, body.due_days, body.version)


@router.post("/{claim_id}/resume", response_model=ClaimDetail)
def resume(claim_id: int, body: ActionIn, db: DB, user: CurrentUser) -> ClaimDetail:
    return _run(db, user, claim_id, svc.resume, body.version)


@router.post("/{claim_id}/decision", response_model=ClaimDetail)
def decision(claim_id: int, body: DecisionIn, db: DB, user: CurrentUser) -> ClaimDetail:
    return _run(
        db,
        user,
        claim_id,
        svc.decide,
        body.outcome,
        body.reason,
        body.confirm_high_risk,
        body.version,
    )


# --- attachments and tasks (ready for the future phone intake) -----------------------------------------------
@router.post("/{claim_id}/attachments", status_code=status.HTTP_201_CREATED)
def add_attachment(
    claim_id: int, body: AttachmentIn, db: DB, actor: Annotated[IntakeActor, Depends(intake_actor)]
) -> dict[str, int]:
    try:
        svc.load_claim(db, claim_id)
    except LookupError as exc:
        raise _not_found(exc) from exc
    a = Attachment(
        claim_id=claim_id,
        type=AttachmentType(body.type),
        url=body.url,
        meta=body.metadata,
        created_by=actor.user.id if actor.user else None,
    )
    db.add(a)
    db.flush()
    record(
        db,
        "attachment.added",
        claim_id=claim_id,
        actor_id=actor.user.id if actor.user else None,
        actor_type=ActorType.USER if actor.user else ActorType.SYSTEM,
        details={"type": body.type},
    )
    return {"id": a.id}


@router.post("/{claim_id}/tasks", status_code=status.HTTP_201_CREATED)
def add_task(
    claim_id: int, body: TaskIn, db: DB, actor: Annotated[IntakeActor, Depends(intake_actor)]
) -> dict[str, int]:
    try:
        svc.load_claim(db, claim_id)
    except LookupError as exc:
        raise _not_found(exc) from exc
    t = Task(
        claim_id=claim_id,
        type=TaskType(body.type),
        title=body.title,
        priority=body.priority,
        due_at=body.due_at,
        status=TaskStatus.OPEN,
        created_by=actor.user.id if actor.user else None,
    )
    db.add(t)
    db.flush()
    record(
        db,
        "task.created",
        claim_id=claim_id,
        actor_id=actor.user.id if actor.user else None,
        actor_type=ActorType.USER if actor.user else ActorType.SYSTEM,
        details={"type": body.type},
    )
    return {"id": t.id}


@router.get("/{claim_id}/views/count")
def view_count(
    claim_id: int, db: DB, user: Annotated[User, Depends(require(Role.SUPERVISOR))]
) -> dict[str, int]:
    n = db.scalar(
        select(func.count(AuditLog.id)).where(
            AuditLog.claim_id == claim_id, AuditLog.action == "claim.viewed"
        )
    )
    return {"views": int(n or 0)}
