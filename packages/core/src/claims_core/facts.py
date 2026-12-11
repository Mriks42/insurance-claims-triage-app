"""Investigation facts panel: deterministic facts from the database, each with its source.

No model, no LLM. Includes the guideline red flags that apply (rules from
docs/fraud_guidelines/red_flags.yaml, with how often each applies across decided claims) and the
five most similar decided claims (nearest neighbours on the scorer's feature vector).
"""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from claims_core.enums import CLOSED_STATUSES, Fault
from claims_core.guidelines import guideline_dir
from claims_core.models import Case, Claim, ClaimFeatures, Decision, GuidelineChunk, Policy, Score

SOURCE_POLICY = "Policy record"
SOURCE_INTAKE = "Claim intake"


@dataclass(frozen=True)
class ClaimFacts:
    """The raw values the rules and the panel use (one claim)."""

    policy_to_accident_days: int | None
    accident_to_filing_days: int
    policy_to_claim_days: int | None
    address_change_days_before_claim: int | None
    past_claims: int
    police_report_filed: bool
    witness_present: bool
    at_fault: bool
    vehicle_value: int
    coverage: str
    deductible: int


def claim_facts(claim: Claim, policy: Policy, earlier_claims_on_policy: int = 0) -> ClaimFacts:
    filed = claim.filed_at.date()
    return ClaimFacts(
        policy_to_accident_days=(claim.accident_date - policy.start_date).days
        if policy.start_date
        else None,
        accident_to_filing_days=max(0, (filed - claim.accident_date).days),
        policy_to_claim_days=(filed - policy.start_date).days if policy.start_date else None,
        address_change_days_before_claim=(filed - policy.address_changed_on).days
        if policy.address_changed_on
        else None,
        past_claims=policy.past_claims_count + earlier_claims_on_policy,
        police_report_filed=claim.police_report_filed,
        witness_present=claim.witness_present,
        at_fault=claim.fault == Fault.POLICY_HOLDER,
        vehicle_value=policy.vehicle_value,
        coverage=policy.coverage,
        deductible=policy.deductible,
    )


# --- red flag rules -----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_rules(path: str | None = None) -> list[dict[str, Any]]:
    p = Path(path) if path else guideline_dir() / "red_flags.yaml"
    return list(yaml.safe_load(p.read_text())["rules"])


def rule_applies(
    rule: dict[str, Any], f: ClaimFacts, rules_by_id: dict[str, dict[str, Any]]
) -> bool:
    kind, p = rule["kind"], rule.get("params", {})
    if kind == "policy_to_accident_lte":
        return f.policy_to_accident_days is not None and 0 <= f.policy_to_accident_days <= p["days"]
    if kind == "policy_to_claim_lte":
        return f.policy_to_claim_days is not None and 0 <= f.policy_to_claim_days <= p["days"]
    if kind == "address_change_within":
        return (
            f.address_change_days_before_claim is not None
            and f.address_change_days_before_claim <= p["days"]
        )
    if kind == "no_report_no_witness":
        return not f.police_report_filed and not f.witness_present
    if kind == "at_fault_no_report":
        return f.at_fault and not f.police_report_filed
    if kind == "value_and_coverage":
        return f.vehicle_value >= p["min_value"] and f.coverage == p["coverage"]
    if kind == "deductible_at_least":
        return f.deductible >= p["amount"]
    if kind == "past_claims_more_than":
        return f.past_claims > p["count"]
    if kind == "filed_after_at_least":
        return f.accident_to_filing_days >= p["days"]
    if kind == "all_of":
        return all(rule_applies(rules_by_id[r], f, rules_by_id) for r in p["rules"])
    raise ValueError(f"Unknown red flag kind {kind!r}")


def applying_rules(f: ClaimFacts) -> list[dict[str, Any]]:
    rules = load_rules()
    by_id = {r["id"]: r for r in rules}
    return [r for r in rules if rule_applies(r, f, by_id)]


_base_rates: tuple[float, dict[str, float]] | None = None


def red_flag_base_rates(session: Session, ttl_seconds: float = 600) -> dict[str, float]:
    """Share of decided claims each flag applies to (cached; decided claims change slowly)."""
    global _base_rates
    if _base_rates and time.monotonic() - _base_rates[0] < ttl_seconds:
        return _base_rates[1]
    rows = session.execute(
        select(Claim, Policy)
        .join(Policy, Policy.id == Claim.policy_id)
        .join(Case, Case.claim_id == Claim.id)
        .where(Case.status.in_(CLOSED_STATUSES))
    ).all()
    rules = load_rules()
    by_id = {r["id"]: r for r in rules}
    counts = dict.fromkeys(by_id, 0)
    for claim, policy in rows:
        f = claim_facts(claim, policy)
        for r in rules:
            counts[r["id"]] += rule_applies(r, f, by_id)
    n = max(1, len(rows))
    rates = {k: round(v / n, 4) for k, v in counts.items()}
    _base_rates = (time.monotonic(), rates)
    return rates


def _chunk_for(session: Session, doc: str, section: str) -> GuidelineChunk | None:
    return session.scalars(
        select(GuidelineChunk).where(
            GuidelineChunk.doc_slug == doc, GuidelineChunk.section_path.like(f"% › {section} %")
        )
    ).first()


# --- the panel ------------------------------------------------------------------------------------
def _days(n: int, unit: str = "day") -> str:
    return f"{n:,} {unit}{'' if n == 1 else 's'}"


def _date(d: dt.date | None) -> str:
    return f"{d:%b} {d.day}, {d.year}" if d else ""


def facts_panel(session: Session, claim_id: int) -> dict[str, Any]:
    claim = session.get(Claim, claim_id)
    if claim is None:
        raise LookupError(f"claim {claim_id} not found")
    policy = session.get(Policy, claim.policy_id)
    assert policy is not None
    earlier = (
        session.scalar(
            select(func.count(Claim.id)).where(
                Claim.policy_id == policy.id, Claim.filed_at < claim.filed_at
            )
        )
        or 0
    )
    f = claim_facts(claim, policy, earlier)

    facts: list[dict[str, Any]] = []
    if f.policy_to_accident_days is None:
        facts.append(
            {
                "key": "policy_to_accident",
                "label": "Policy start to accident",
                "value": None,
                "text": "Policy start date is not on record",
                "source": SOURCE_POLICY,
            }
        )
    else:
        facts.append(
            {
                "key": "policy_to_accident",
                "label": "Policy start to accident",
                "value": f.policy_to_accident_days,
                "text": f"Accident happened {_days(f.policy_to_accident_days)} after the policy started "
                f"({_date(policy.start_date)})",
                "source": f"{SOURCE_POLICY} (start date) and {SOURCE_INTAKE.lower()} (accident date)",
            }
        )
    facts.append(
        {
            "key": "accident_to_filing",
            "label": "Accident to filing",
            "value": f.accident_to_filing_days,
            "text": "Claim filed the same day as the accident"
            if f.accident_to_filing_days == 0
            else f"Claim filed {_days(f.accident_to_filing_days)} after the accident",
            "source": SOURCE_INTAKE,
        }
    )
    if f.address_change_days_before_claim is None:
        facts.append(
            {
                "key": "address_change",
                "label": "Address change",
                "value": None,
                "text": "No address change on record",
                "source": SOURCE_POLICY,
            }
        )
    else:
        facts.append(
            {
                "key": "address_change",
                "label": "Address change",
                "value": f.address_change_days_before_claim,
                "text": f"Address changed {_days(f.address_change_days_before_claim)} before the claim "
                f"({_date(policy.address_changed_on)})",
                "source": SOURCE_POLICY,
            }
        )
    facts.append(
        {
            "key": "past_claims",
            "label": "Previous claims",
            "value": f.past_claims,
            "text": "No previous claims on record"
            if f.past_claims == 0
            else f"{f.past_claims} previous claim{'' if f.past_claims == 1 else 's'} on record",
            "source": f"{SOURCE_POLICY} (claims history)"
            + (" and earlier claims in this system" if earlier else ""),
        }
    )
    facts.append(
        {
            "key": "police_report",
            "label": "Police report",
            "value": f.police_report_filed,
            "text": "Police report filed" if f.police_report_filed else "No police report filed",
            "source": SOURCE_INTAKE,
        }
    )
    facts.append(
        {
            "key": "witness",
            "label": "Witness",
            "value": f.witness_present,
            "text": "Independent witness present"
            if f.witness_present
            else "No independent witness",
            "source": SOURCE_INTAKE,
        }
    )

    base = red_flag_base_rates(session)
    flags = []
    for r in applying_rules(f):
        chunk = _chunk_for(session, r["guideline"]["doc"], r["guideline"]["section"])
        flags.append(
            {
                "id": r["id"],
                "title": r["title"],
                "base_rate": base.get(r["id"]),
                "guideline": None
                if chunk is None
                else {
                    "chunk_id": chunk.id,
                    "doc_title": chunk.doc_title,
                    "section": chunk.section_path.split(" › ")[-1],
                },
                "source": "Guideline rule (docs/fraud_guidelines/red_flags.yaml)",
            }
        )
    return {
        "claim_id": claim_id,
        "facts": facts,
        "red_flags": flags,
        "similar_claims": similar_decided_claims(session, claim_id),
    }


def similar_decided_claims(session: Session, claim_id: int, k: int = 5) -> list[dict[str, Any]]:
    mine = session.get(ClaimFeatures, claim_id)
    if mine is None or mine.embedding is None:
        return []
    distance = ClaimFeatures.embedding.l2_distance(mine.embedding)
    rows = session.execute(
        select(
            Claim.id,
            Claim.claim_number,
            Case.status,
            Score.tier,
            Decision.decided_at,
            Decision.is_simulated,
            distance,
        )
        .join(Claim, Claim.id == ClaimFeatures.claim_id)
        .join(Case, Case.claim_id == Claim.id)
        .join(Decision, Decision.claim_id == Claim.id)
        .join(Score, (Score.claim_id == Claim.id) & Score.is_current.is_(True))
        .where(
            Case.status.in_(CLOSED_STATUSES),
            Claim.id != claim_id,
            ClaimFeatures.embedding.is_not(None),
        )
        .order_by(distance)
        .limit(k)
    ).all()
    return [
        {
            "claim_id": r[0],
            "claim_number": r[1],
            "outcome": r[2].value,
            "tier": r[3].value,
            "decided_at": r[4].isoformat(),
            "simulated": r[5],
            "distance": round(float(r[6]), 3),
            "source": "Most similar decided claims in this system (nearest on the model's inputs)",
        }
        for r in rows
    ]
