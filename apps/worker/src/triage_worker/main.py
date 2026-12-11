"""Background worker: claims jobs from the Postgres job table and runs them.

Jobs (M2): score_claim. Briefs and guideline embeddings arrive in M3.
Wakes on LISTEN/NOTIFY with a 2-second polling fallback; a reaper requeues stuck jobs.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import signal
import socket
import time
from collections.abc import Callable
from typing import Any

import psycopg
from claims_core import jobs
from claims_core.audit import record
from claims_core.db import app_engine, session_scope
from claims_core.enums import ActorType, CaseStatus, Tier
from claims_core.models import Case, Claim, ClaimFeatures
from claims_core.scorer_client import ScorerError
from claims_core.scorer_client import score as score_claims
from claims_core.scoring import SLA_DAYS, store_score
from claims_core.settings import get_settings
from sqlalchemy import select
from sqlalchemy.orm import Session

log = logging.getLogger("triage_worker")


class PermanentJobError(RuntimeError):
    """The job can never succeed (bad input); don't retry."""


def handle_score_claim(session: Session, payload: dict[str, Any]) -> None:
    claim_id = int(payload["claim_id"])
    features = session.get(ClaimFeatures, claim_id)
    if features is None:
        raise PermanentJobError(f"Claim {claim_id} has no features")
    try:
        response = score_claims([(claim_id, features.features)])
    except ScorerError as exc:
        raise RuntimeError(str(exc)) from exc  # transient: retried with backoff
    result = response["results"][0]
    if not result["ok"]:
        raise PermanentJobError(result["error"])
    claim = session.get(Claim, claim_id)
    case = session.scalars(select(Case).where(Case.claim_id == claim_id)).one()
    now = jobs.utcnow()
    if payload.get("arrival"):
        # a held-back late claim arriving in the queue now
        record(
            session,
            "claim.filed",
            claim_id=claim_id,
            actor_type=ActorType.SYSTEM,
            details={"source": claim.source if claim else None, "arrival": True},
            at=now,
        )
    store_score(session, claim_id, result, at=now)
    if case.status == CaseStatus.NEW:
        case.status = CaseStatus.SCORED
        case.sla_due_at = case.opened_at + dt.timedelta(days=SLA_DAYS[Tier(result["tier"])])
        record(
            session,
            "case.status_changed",
            claim_id=claim_id,
            actor_type=ActorType.SYSTEM,
            details={"from": CaseStatus.NEW.value, "to": CaseStatus.SCORED.value},
            at=now,
        )


HANDLERS: dict[str, Callable[[Session, dict[str, Any]], None]] = {"score_claim": handle_score_claim}


def run_once(worker_id: str) -> bool:
    """Claim and run one job. Returns False when nothing was ready."""
    with session_scope() as s:
        job = jobs.claim_next(s, worker_id, list(HANDLERS))
        if job is None:
            return False
        job_id, job_type, payload = job.id, job.type, dict(job.payload)
    try:
        with session_scope() as s:
            HANDLERS[job_type](s, payload)
        with session_scope() as s:
            jobs.mark_done(s, job_id)
        log.info("job %s %s done", job_id, job_type)
    except PermanentJobError as exc:
        with session_scope() as s:
            j = s.get(jobs.Job, job_id)
            if j is not None:
                j.attempts = j.max_attempts
            jobs.mark_failed(s, job_id, f"permanent: {exc}")
        log.warning("job %s %s failed permanently: %s", job_id, job_type, exc)
    except Exception as exc:
        with session_scope() as s:
            jobs.mark_failed(s, job_id, repr(exc))
        log.warning("job %s %s failed, will retry: %s", job_id, job_type, exc)
    return True


def _listen_connection() -> psycopg.Connection[Any] | None:
    dsn = get_settings().database_url.replace("postgresql+psycopg://", "postgresql://")
    try:
        conn = psycopg.connect(dsn, autocommit=True)
        conn.execute(f"LISTEN {jobs.NOTIFY_CHANNEL}")
        return conn
    except psycopg.Error as exc:
        log.warning("LISTEN unavailable (%s); polling only", exc)
        return None


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    worker_id = f"{socket.gethostname()}-{os.getpid()}"
    stopping = False

    def _stop(*_: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    app_engine()  # fail fast if the database URL is wrong
    listener = _listen_connection()
    last_reap = 0.0
    log.info("worker %s started (jobs: %s)", worker_id, ", ".join(HANDLERS))
    while not stopping:
        if time.monotonic() - last_reap > 60:
            with session_scope() as s:
                n = jobs.reap_stuck(s)
            if n:
                log.warning("requeued %d stuck jobs", n)
            last_reap = time.monotonic()
        try:
            worked = run_once(worker_id)
        except Exception:
            log.exception("worker loop error")
            worked = False
        if worked:
            continue
        if listener is not None:
            try:
                for _ in listener.notifies(timeout=2.0, stop_after=1):
                    break
            except psycopg.Error:
                listener = _listen_connection()
                time.sleep(2)
        else:
            time.sleep(2)
    log.info("worker %s stopped", worker_id)


if __name__ == "__main__":
    main()
