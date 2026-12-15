"""Background worker: claims jobs from the Postgres job table and runs them.

Jobs: score_claim (then queues generate_brief), generate_brief, embed_guidelines (also at startup).
Several threads work in parallel; a listener thread wakes them on NOTIFY, with a 2-second
polling fallback; a reaper requeues jobs stuck in `running`.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import signal
import socket
import threading
import time
from collections.abc import Callable
from typing import Any

import psycopg
from claims_core import jobs
from claims_core.audit import record
from claims_core.briefs import (
    PROMPT_VERSION,
    SYSTEM,
    BriefInput,
    build_user_prompt,
    retrieval_query,
    retrieve,
    template_brief,
    validate_citations,
)
from claims_core.db import app_engine, session_scope
from claims_core.embeddings import get_embedder
from claims_core.enums import ActorType, CaseStatus, Tier
from claims_core.facts import facts_panel
from claims_core.guidelines import load_chunks
from claims_core.llm import complete
from claims_core.models import Brief, Case, Claim, ClaimFeatures, GuidelineChunk, Policy, Score
from claims_core.scorer_client import ScorerError
from claims_core.scorer_client import score as score_claims
from claims_core.scoring import SLA_DAYS, store_score
from claims_core.settings import get_settings
from claims_core.vehicles import describe_vehicle
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

log = logging.getLogger("triage_worker")


class PermanentJobError(RuntimeError):
    """The job can never succeed (bad input); don't retry."""


# --- scoring ---------------------------------------------------------------------------------------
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
    if payload.get("arrival"):  # a held-back late claim arriving in the queue now
        record(
            session,
            "claim.filed",
            claim_id=claim_id,
            actor_type=ActorType.SYSTEM,
            details={"source": claim.source.value if claim else None, "arrival": True},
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
    # a claim that just arrived is about to be opened: its brief goes ahead of the seeded backlog
    jobs.enqueue(
        session, "generate_brief", {"claim_id": claim_id}, priority=jobs.PRIORITY_INTERACTIVE
    )


# --- briefs ------------------------------------------------------------------------------------------
def build_brief_input(session: Session, claim_id: int) -> BriefInput | None:
    claim = session.get(Claim, claim_id)
    score = session.scalars(
        select(Score).where(Score.claim_id == claim_id, Score.is_current.is_(True))
    ).first()
    if claim is None:
        raise PermanentJobError(f"Claim {claim_id} not found")
    if score is None:
        return None
    policy = session.get(Policy, claim.policy_id)
    assert policy is not None
    panel = facts_panel(session, claim_id)
    reasons = [r["sentence"] for r in score.reason_codes]
    flags = [f["title"] for f in panel["red_flags"]]
    passages = retrieve(
        session, get_embedder(), retrieval_query(reasons, flags, claim.description or "")
    )
    if (
        not passages
    ):  # guidelines not embedded yet: retry rather than write a brief with nothing to cite
        raise RuntimeError("Guideline passages aren't embedded yet")
    return BriefInput(
        claim_number=claim.claim_number,
        tier=score.tier.value,
        percentile=score.percentile,
        reasons=reasons,
        claim_amount=float(claim.claim_amount),
        coverage=policy.coverage,
        vehicle=describe_vehicle(
            policy.vehicle_make_display,
            policy.vehicle_category,
            policy.vehicle_age_band,
            policy.vehicle_model,
        ),
        accident_area=claim.accident_area,
        fault=claim.fault.value,
        police_report_filed=claim.police_report_filed,
        witness_present=claim.witness_present,
        description=claim.description or "",
        facts=[f["text"] for f in panel["facts"]],
        red_flags=flags,
        passages=passages,
    )


def handle_generate_brief(session: Session, payload: dict[str, Any]) -> None:
    claim_id = int(payload["claim_id"])
    b = build_brief_input(session, claim_id)
    if b is None:
        raise RuntimeError(f"Claim {claim_id} isn't scored yet")  # retried once scoring is done
    result = complete(SYSTEM, build_user_prompt(b), effort="medium", max_tokens=6000)
    dropped: list[str] = []
    if result.text:
        text, cited, dropped = validate_citations(result.text, b.passages)
        generated_by = result.generated_by
    else:
        text, cited = template_brief(b)
        generated_by = result.generated_by
    session.add(
        Brief(
            claim_id=claim_id,
            text_md=text,
            cited_passages=cited,
            generated_by=generated_by,
            prompt_version=PROMPT_VERSION,
        )
    )
    record(
        session,
        "brief.generated",
        claim_id=claim_id,
        actor_type=ActorType.SYSTEM,
        details={
            "generated_by": generated_by,
            "citations": len(cited),
            "dropped_citations": dropped,
        },
    )


# --- guideline embeddings ---------------------------------------------------------------------------
def sync_guidelines(session: Session) -> int:
    """Embed new or changed guideline passages; delete ones that no longer exist."""
    embedder = get_embedder()
    chunks = load_chunks()
    existing = {(c.doc_slug, c.section_path): c for c in session.scalars(select(GuidelineChunk))}
    changed = [
        c
        for c in chunks
        if existing.get((c.doc_slug, c.section_path)) is None
        or existing[(c.doc_slug, c.section_path)].content_hash != c.content_hash(embedder.name)
    ]
    if changed:
        vectors = embedder.embed([f"{c.section_path}\n{c.text}" for c in changed])
        for c, v in zip(changed, vectors, strict=True):
            row = existing.get((c.doc_slug, c.section_path)) or GuidelineChunk(
                doc_slug=c.doc_slug, section_path=c.section_path
            )
            row.doc_title, row.text, row.retrievable = c.doc_title, c.text, c.retrievable
            row.embedding, row.content_hash = v, c.content_hash(embedder.name)
            session.add(row)
    keep = {(c.doc_slug, c.section_path) for c in chunks}
    stale = [row.id for key, row in existing.items() if key not in keep]
    if stale:
        session.execute(delete(GuidelineChunk).where(GuidelineChunk.id.in_(stale)))
    log.info(
        "guidelines: %d passages, %d (re)embedded with %s, %d removed",
        len(chunks),
        len(changed),
        embedder.name,
        len(stale),
    )
    return len(changed)


def handle_embed_guidelines(session: Session, payload: dict[str, Any]) -> None:
    sync_guidelines(session)


HANDLERS: dict[str, Callable[[Session, dict[str, Any]], None]] = {
    "score_claim": handle_score_claim,
    "generate_brief": handle_generate_brief,
    "embed_guidelines": handle_embed_guidelines,
}


# --- loop ----------------------------------------------------------------------------------------------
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


def _listen(wake: threading.Event, stopping: threading.Event) -> None:
    dsn = get_settings().database_url.replace("postgresql+psycopg://", "postgresql://")
    while not stopping.is_set():
        try:
            with psycopg.connect(dsn, autocommit=True) as conn:
                conn.execute(f"LISTEN {jobs.NOTIFY_CHANNEL}")
                while not stopping.is_set():
                    for _ in conn.notifies(timeout=2.0, stop_after=1):
                        wake.set()
        except psycopg.Error as exc:
            log.warning("LISTEN connection lost (%s); retrying", exc)
            time.sleep(2)


def _work(worker_id: str, wake: threading.Event, stopping: threading.Event) -> None:
    while not stopping.is_set():
        try:
            if run_once(worker_id):
                continue
        except Exception:
            log.exception("worker loop error")
        wake.wait(timeout=2.0)
        wake.clear()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    stopping, wake = threading.Event(), threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    app_engine()
    with session_scope() as s:
        sync_guidelines(s)
    n = max(1, int(os.environ.get("WORKER_CONCURRENCY", "4")))
    base = f"{socket.gethostname()}-{os.getpid()}"
    threads = [threading.Thread(target=_listen, args=(wake, stopping), daemon=True)]
    threads += [
        threading.Thread(target=_work, args=(f"{base}-{i}", wake, stopping), daemon=True)
        for i in range(n)
    ]
    for t in threads:
        t.start()
    log.info("worker %s started with %d threads (jobs: %s)", base, n, ", ".join(HANDLERS))
    last_reap = 0.0
    while not stopping.is_set():
        if time.monotonic() - last_reap > 60:
            with session_scope() as s:
                reaped = jobs.reap_stuck(s)
            if reaped:
                log.warning("requeued %d stuck jobs", reaped)
            last_reap = time.monotonic()
        stopping.wait(timeout=5.0)
    log.info("worker %s stopping", base)


if __name__ == "__main__":
    main()
