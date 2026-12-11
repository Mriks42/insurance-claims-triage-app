"""Outcome simulator: SIMULATED history for the app. Everything it writes is marked is_simulated.

- `simulate_history` (truth role): past claims are walked through the lifecycle using their tier
  and the ground-truth label, with realistic noise (SIU confirms most fraud, manual review and the
  approve path miss some). Every decision has a person attached and a reason starting "[Simulated]".
- `simulate_in_flight` (app role, NO labels): some incoming claims are already assigned, in review,
  referred to SIU or waiting on information, based on tier and age only, so each role's queue has
  realistic work in progress.

Run on its own (idempotent): python infra/scripts/simulate_outcomes.py
"""

from __future__ import annotations

import datetime as dt
import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from claims_core.audit import record
from claims_core.enums import (
    ActorType,
    CaseStatus,
    DecisionOutcome,
    Role,
    TaskStatus,
    TaskType,
    Tier,
)
from claims_core.models import Case, Claim, Decision, GroundTruth, Score, Task, User
from claims_core.scoring import SLA_DAYS
from sqlalchemy import select
from sqlalchemy.orm import Session

log = logging.getLogger(__name__)
SIMULATED = "[Simulated] "

REASONS = {
    DecisionOutcome.APPROVED: [
        "Documentation is consistent with the reported incident.",
        "Repair estimate checked against the vehicle value; no concerns.",
        "Statements and photos match the reported damage.",
    ],
    DecisionOutcome.DENIED_FRAUD: [
        "Damage pattern is inconsistent with the reported accident.",
        "Investigation confirmed indicators of a staged accident.",
        "Claimant's account conflicted with the evidence gathered.",
    ],
    DecisionOutcome.CLOSED_INSUFFICIENT_INFO: [
        "Claimant did not provide the requested documents in time.",
        "Unable to verify the incident with the information supplied.",
    ],
}
# P(outcome) for a claim that reaches SIU
SIU = {
    True: [
        (DecisionOutcome.DENIED_FRAUD, 0.85),
        (DecisionOutcome.CLOSED_INSUFFICIENT_INFO, 0.10),
        (DecisionOutcome.APPROVED, 0.05),
    ],
    False: [
        (DecisionOutcome.APPROVED, 0.90),
        (DecisionOutcome.CLOSED_INSUFFICIENT_INFO, 0.08),
        (DecisionOutcome.DENIED_FRAUD, 0.02),
    ],
}
# first human step by tier: refer to SIU, approve, or close for insufficient information
FIRST_STEP = {
    (Tier.HIGH, True): [("refer", 1.0)],
    (Tier.HIGH, False): [("refer", 1.0)],
    (Tier.MEDIUM, True): [("refer", 0.60), ("approve", 0.30), ("insufficient", 0.10)],
    (Tier.MEDIUM, False): [("approve", 0.93), ("refer", 0.05), ("insufficient", 0.02)],
    (Tier.LOW, True): [("approve", 0.90), ("refer", 0.10)],
    (Tier.LOW, False): [("approve", 0.98), ("refer", 0.01), ("insufficient", 0.01)],
}
REVIEW_DAYS = {Tier.HIGH: 1.5, Tier.MEDIUM: 6.0, Tier.LOW: 2.5}  # median days to the first decision


def _pick[T](rng: np.random.Generator, options: Sequence[tuple[T, float]]) -> T:
    values, probs = zip(*options, strict=True)
    p = np.asarray(probs, dtype=float)
    return values[int(rng.choice(len(values), p=p / p.sum()))]


@dataclass
class Team:
    adjusters: list[User]
    investigators: list[User]
    supervisors: list[User]

    @staticmethod
    def load(session: Session) -> Team:
        users = list(
            session.scalars(select(User).where(User.is_active.is_(True)).order_by(User.id))
        )
        return Team(
            adjusters=[u for u in users if u.role == Role.ADJUSTER],
            investigators=[u for u in users if u.role == Role.INVESTIGATOR],
            supervisors=[u for u in users if u.role == Role.SUPERVISOR],
        )


@dataclass
class Timeline:
    """Event times for one claim, kept in order and before `limit`."""

    start: dt.datetime
    limit: dt.datetime
    events: list[dt.datetime] = field(default_factory=list)

    def next(self, after_days: float) -> dt.datetime:
        last = self.events[-1] if self.events else self.start
        t = last + dt.timedelta(days=max(after_days, 0.02))
        if t >= self.limit:  # keep everything in the past, still in order
            t = last + (self.limit - last) * 0.5
        self.events.append(t)
        return t


def _status(
    session: Session, case: Case, claim_id: int, to: CaseStatus, actor: User, at: dt.datetime
) -> None:
    record(
        session,
        "case.status_changed",
        claim_id=claim_id,
        actor_id=actor.id,
        actor_type=ActorType.SIMULATOR,
        details={"from": case.status.value, "to": to.value},
        at=at,
        is_simulated=True,
    )
    case.status = to


def _assign(
    session: Session, case: Case, claim_id: int, to: User, by: User, at: dt.datetime
) -> None:
    record(
        session,
        "case.assigned",
        claim_id=claim_id,
        actor_id=by.id,
        actor_type=ActorType.SIMULATOR,
        details={"from": case.assignee_id, "to": to.id},
        at=at,
        is_simulated=True,
    )
    case.assignee_id = to.id


def _decide(
    session: Session,
    case: Case,
    claim_id: int,
    outcome: DecisionOutcome,
    by: User,
    at: dt.datetime,
    rng: np.random.Generator,
) -> None:
    reasons = REASONS[outcome]
    session.add(
        Decision(
            claim_id=claim_id,
            case_id=case.id,
            outcome=outcome,
            decided_by=by.id,
            decided_at=at,
            reason=SIMULATED + reasons[int(rng.integers(0, len(reasons)))],
            is_simulated=True,
        )
    )
    record(
        session,
        "decision.created",
        claim_id=claim_id,
        actor_id=by.id,
        actor_type=ActorType.SIMULATOR,
        details={"outcome": outcome.value},
        at=at,
        is_simulated=True,
    )
    _status(session, case, claim_id, CaseStatus(outcome.value), by, at)
    case.closed_at = at


def simulate_history(
    session: Session,
    history_cutoff: dt.datetime,
    now: dt.datetime,
    seed: int = 7,
    claim_ids: Sequence[int] | None = None,
) -> Counter[str]:
    """Decide every undecided claim filed on or before `history_cutoff`. Needs the truth role."""
    rng = np.random.default_rng(seed)
    team = Team.load(session)
    rows = session.execute(
        select(Claim, Case, Score.tier, GroundTruth.fraud_found)
        .join(Case, Case.claim_id == Claim.id)
        .join(Score, (Score.claim_id == Claim.id) & Score.is_current.is_(True))
        .join(GroundTruth, GroundTruth.claim_id == Claim.id)
        .where(
            Claim.id.in_(list(claim_ids))
            if claim_ids is not None
            else Claim.filed_at <= history_cutoff,
            Case.status == CaseStatus.SCORED,
        )
        .order_by(Claim.filed_at, Claim.id)
    ).all()
    counts: Counter[str] = Counter()
    for claim, case, tier, fraud in rows:
        tl = Timeline(
            start=claim.filed_at, limit=now - dt.timedelta(hours=float(rng.uniform(1, 48)))
        )
        adjuster = team.adjusters[int(rng.integers(0, len(team.adjusters)))]
        supervisor = team.supervisors[0]
        t = tl.next(float(rng.uniform(0.05, 1.5)))
        _assign(session, case, claim.id, adjuster, supervisor, t)
        _status(session, case, claim.id, CaseStatus.IN_REVIEW, adjuster, t)
        step = _pick(rng, FIRST_STEP[(Tier(tier), bool(fraud))])
        t = tl.next(float(rng.lognormal(np.log(REVIEW_DAYS[Tier(tier)]), 0.5)))
        if step == "refer":
            _status(session, case, claim.id, CaseStatus.REFERRED_TO_SIU, adjuster, t)
            investigator = team.investigators[int(rng.integers(0, len(team.investigators)))]
            _assign(
                session,
                case,
                claim.id,
                investigator,
                supervisor,
                tl.next(float(rng.uniform(0.05, 1.0))),
            )
            outcome = cast(DecisionOutcome, _pick(rng, SIU[bool(fraud)]))
            _decide(
                session,
                case,
                claim.id,
                outcome,
                investigator,
                tl.next(float(rng.lognormal(np.log(18), 0.45))),
                rng,
            )
            counts[f"siu:{outcome.value}"] += 1
        elif step == "approve":
            _decide(session, case, claim.id, DecisionOutcome.APPROVED, adjuster, t, rng)
            counts["adjuster:approved"] += 1
        else:
            _decide(
                session, case, claim.id, DecisionOutcome.CLOSED_INSUFFICIENT_INFO, adjuster, t, rng
            )
            counts["adjuster:closed_insufficient_info"] += 1
        case.opened_at = claim.filed_at
        case.sla_due_at = claim.filed_at + dt.timedelta(days=SLA_DAYS[Tier(tier)])
    log.info("Simulated outcomes for %d past claims: %s", len(rows), dict(counts))
    return counts


def simulate_in_flight(
    session: Session,
    history_cutoff: dt.datetime,
    now: dt.datetime,
    seed: int = 11,
    claim_ids: Sequence[int] | None = None,
) -> Counter[str]:
    """Work in progress on incoming claims, from tier and age only. Reads no labels (app role)."""
    rng = np.random.default_rng(seed)
    team = Team.load(session)
    rows = session.execute(
        select(Claim, Case, Score.tier)
        .join(Case, Case.claim_id == Claim.id)
        .join(Score, (Score.claim_id == Claim.id) & Score.is_current.is_(True))
        .where(
            Claim.id.in_(list(claim_ids))
            if claim_ids is not None
            else Claim.filed_at > history_cutoff,
            Claim.filed_at <= now,
            Case.status == CaseStatus.SCORED,
        )
        .order_by(Claim.filed_at, Claim.id)
    ).all()
    counts: Counter[str] = Counter()
    for claim, case, tier in rows:
        age_days = (now - claim.filed_at).total_seconds() / 86400
        if age_days < 0.5:
            counts["untouched"] += 1
            continue
        tier = Tier(tier)
        r = rng.random()
        take = {Tier.HIGH: 0.85, Tier.MEDIUM: 0.6, Tier.LOW: 0.45}[tier]
        if r > take:
            counts["unassigned"] += 1
            continue
        tl = Timeline(start=claim.filed_at, limit=now - dt.timedelta(minutes=30))
        adjuster = team.adjusters[int(rng.integers(0, len(team.adjusters)))]
        t = tl.next(float(rng.uniform(0.05, min(1.0, age_days / 2))))
        _assign(session, case, claim.id, adjuster, team.supervisors[0], t)
        _status(session, case, claim.id, CaseStatus.IN_REVIEW, adjuster, t)
        refer_p = {Tier.HIGH: 0.7, Tier.MEDIUM: 0.12, Tier.LOW: 0.0}[tier]
        if age_days > 1 and rng.random() < refer_p:
            _status(
                session,
                case,
                claim.id,
                CaseStatus.REFERRED_TO_SIU,
                adjuster,
                tl.next(float(rng.uniform(0.1, 1.0))),
            )
            if rng.random() < 0.6:
                inv = team.investigators[int(rng.integers(0, len(team.investigators)))]
                _assign(
                    session,
                    case,
                    claim.id,
                    inv,
                    team.supervisors[0],
                    tl.next(float(rng.uniform(0.05, 0.5))),
                )
            else:
                case.assignee_id = None  # waiting in the SIU queue
            counts["referred_to_siu"] += 1
        elif age_days > 2 and rng.random() < 0.08:
            t = tl.next(float(rng.uniform(0.2, 1.0)))
            case.previous_status = case.status
            _status(session, case, claim.id, CaseStatus.PENDING_INFO, adjuster, t)
            case.paused_at = t
            session.add(
                Task(
                    claim_id=claim.id,
                    type=TaskType.REQUEST_INFO,
                    title="Waiting for repair estimate and photos",
                    due_at=t + dt.timedelta(days=7),
                    status=TaskStatus.OPEN,
                    assignee_id=adjuster.id,
                    created_by=adjuster.id,
                )
            )
            counts["pending_info"] += 1
        else:
            counts["in_review"] += 1
    log.info("Work in progress on %d incoming claims: %s", len(rows), dict(counts))
    return counts


def main() -> None:
    """Standalone run: simulate outcomes for any undecided past claims (uses the seed run's cutoff)."""
    from claims_core.db import app_engine, session_scope, truth_engine
    from claims_core.models import SeedRun

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with session_scope(app_engine()) as s:
        run = s.scalars(select(SeedRun).order_by(SeedRun.id.desc())).first()
        if run is None:
            raise SystemExit("No seed run found; run the seed first")
        cutoff = dt.datetime.fromisoformat(run.notes["history_cutoff"])
    now = dt.datetime.now(dt.UTC)
    with session_scope(truth_engine()) as s:
        simulate_history(s, cutoff, now)


if __name__ == "__main__":
    main()
