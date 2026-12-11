"""Postgres-backed job queue: SELECT ... FOR UPDATE SKIP LOCKED, no Redis.

Workers claim one ready job at a time in a short transaction, run it outside the lock, then
mark it done or failed. Failures back off exponentially until max_attempts. A reaper returns
jobs stuck in `running` (a worker that died) to the queue.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any

from sqlalchemy import select, text, update
from sqlalchemy.orm import Session

from claims_core.enums import JobStatus
from claims_core.models import Job

NOTIFY_CHANNEL = "jobs"
# Higher runs first. Someone is waiting on interactive work (a claim just filed, a brief open on
# screen); the seed's backlog of briefs is background work.
PRIORITY_BACKGROUND = 0
PRIORITY_INTERACTIVE = 10


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def enqueue(
    session: Session,
    job_type: str,
    payload: dict[str, Any],
    *,
    run_after: dt.datetime | None = None,
    max_attempts: int = 5,
    priority: int = PRIORITY_BACKGROUND,
) -> Job:
    job = Job(
        type=job_type,
        payload=payload,
        status=JobStatus.QUEUED,
        run_after=run_after or utcnow(),
        max_attempts=max_attempts,
        priority=priority,
    )
    session.add(job)
    session.flush()
    session.execute(text("SELECT pg_notify(:ch, :id)"), {"ch": NOTIFY_CHANNEL, "id": str(job.id)})
    return job


def claim_next(session: Session, worker_id: str, types: Sequence[str] | None = None) -> Job | None:
    """Lock and mark the next ready job as running. Call inside its own transaction."""
    q = (
        select(Job)
        .where(Job.status == JobStatus.QUEUED, Job.run_after <= utcnow())
        .order_by(Job.priority.desc(), Job.run_after, Job.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if types:
        q = q.where(Job.type.in_(list(types)))
    job = session.scalars(q).first()
    if job is None:
        return None
    job.status = JobStatus.RUNNING
    job.locked_at = utcnow()
    job.locked_by = worker_id
    job.attempts += 1
    session.flush()
    return job


def mark_done(session: Session, job_id: int) -> None:
    session.execute(
        update(Job)
        .where(Job.id == job_id)
        .values(status=JobStatus.DONE, finished_at=utcnow(), last_error=None)
    )


def mark_failed(session: Session, job_id: int, error: str) -> None:
    job = session.get(Job, job_id)
    if job is None:
        return
    job.last_error = error[:2000]
    if job.attempts >= job.max_attempts:
        job.status = JobStatus.FAILED
        job.finished_at = utcnow()
    else:
        job.status = JobStatus.QUEUED
        job.run_after = utcnow() + dt.timedelta(seconds=min(600, 2**job.attempts * 5))
    job.locked_at = None
    job.locked_by = None


def reap_stuck(session: Session, older_than: dt.timedelta = dt.timedelta(minutes=5)) -> int:
    result = session.execute(
        update(Job)
        .where(Job.status == JobStatus.RUNNING, Job.locked_at < utcnow() - older_than)
        .values(status=JobStatus.QUEUED, locked_at=None, locked_by=None)
    )
    return int(result.rowcount or 0)  # type: ignore[attr-defined]
