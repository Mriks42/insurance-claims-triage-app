"""Inspect a seeded database: counts per tier, label-isolation proofs, and sample claims with all fields.

    docker compose run --rm seed python infra/scripts/inspect_seed.py [N]   # writes data/seed_report.md

The report contains dataset values, so it goes to data/ (git-ignored), never to the repo.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from claims_core.db import app_engine, session_scope, truth_engine
from claims_core.models import (
    AuditLog,
    Case,
    Claim,
    ClaimFeatures,
    Decision,
    GroundTruth,
    Score,
    SeedRun,
    Task,
    User,
)
from claims_core.settings import get_settings
from claims_core.vehicles import describe_vehicle
from model_runtime import resolve_bundle_dir
from sqlalchemy import func, select, text
from sqlalchemy.exc import ProgrammingError


def _iso(v: Any) -> Any:
    return v.isoformat() if hasattr(v, "isoformat") else v


def claim_record(s: Any, claim: Claim) -> dict[str, Any]:
    case = s.scalars(select(Case).where(Case.claim_id == claim.id)).one()
    score = s.scalars(
        select(Score).where(Score.claim_id == claim.id, Score.is_current.is_(True))
    ).first()
    feats = s.get(ClaimFeatures, claim.id)
    decision = s.scalars(select(Decision).where(Decision.claim_id == claim.id)).first()
    users = {u.id: u.full_name for u in s.scalars(select(User))}
    p, c = claim.policy, claim.claimant
    return {
        "claim": {
            "claim_number": claim.claim_number,
            "source": claim.source.value,
            "filed_at": _iso(claim.filed_at),
            "accident_date": _iso(claim.accident_date),
            "accident_location": f"{claim.accident_city}, {claim.accident_state}",
            "accident_area": claim.accident_area,
            "fault": claim.fault.value,
            "police_report_filed": claim.police_report_filed,
            "witness_present": claim.witness_present,
            "injuries_reported": claim.injuries_reported,
            "claim_amount": float(claim.claim_amount),
            "description": claim.description,
            "description_generated_by": claim.description_generated_by,
        },
        "claimant": {
            "name": c.full_name,
            "email": c.email,
            "phone": c.phone,
            "address": f"{c.address_line1}, {c.city}, {c.state} {c.postal_code}",
            "date_of_birth": _iso(c.date_of_birth),
        },
        "policy": {
            "policy_number": p.policy_number,
            "start_date": _iso(p.start_date),
            "coverage": p.coverage,
            "vehicle": describe_vehicle(
                p.vehicle_make_display, p.vehicle_category, p.vehicle_age_band, p.vehicle_model
            ),
            "vehicle_value": p.vehicle_value,
            "deductible": p.deductible,
            "agent_type": p.agent_type,
            "number_of_cars": p.number_of_cars,
            "address_changed_on": _iso(p.address_changed_on),
            "past_claims_count": p.past_claims_count,
        },
        "case": {
            "status": case.status.value,
            "assignee": users.get(case.assignee_id),
            "priority": case.priority,
            "opened_at": _iso(case.opened_at),
            "closed_at": _iso(case.closed_at),
            "sla_due_at": _iso(case.sla_due_at),
        },
        "score": None
        if score is None
        else {
            "tier": score.tier.value,
            "percentile": score.percentile,
            "tier_basis": score.tier_basis,
            "model_version": score.model_version,
            "reasons": [r["sentence"] for r in score.reason_codes],
        },
        "decision": None
        if decision is None
        else {
            "outcome": decision.outcome.value,
            "reason": decision.reason,
            "decided_by": users.get(decision.decided_by),
            "simulated": decision.is_simulated,
        },
        "model_inputs": feats.features if feats else None,
        "audit_trail": [
            f"{_iso(a.at)} {a.action}{' (simulated)' if a.is_simulated else ''}"
            for a in s.scalars(
                select(AuditLog)
                .where(AuditLog.claim_id == claim.id)
                .order_by(AuditLog.at, AuditLog.id)
            )
        ],
    }


def pick_samples(s: Any, n: int) -> list[Claim]:
    """A spread across tiers and statuses, chosen deterministically."""
    wanted = [
        ("high", "denied_fraud"),
        ("high", "approved"),
        ("high", "referred_to_siu"),
        ("medium", "in_review"),
        ("medium", "approved"),
        ("medium", "pending_info"),
        ("low", "approved"),
        ("low", "in_review"),
        ("low", "scored"),
        ("high", "scored"),
    ]
    out: list[Claim] = []
    for tier, status in wanted[:n]:
        claim = s.scalars(
            select(Claim)
            .join(Case, Case.claim_id == Claim.id)
            .join(Score, (Score.claim_id == Claim.id) & Score.is_current.is_(True))
            .where(Score.tier == tier, Case.status == status)
            .order_by(Claim.id)
            .limit(1)
        ).first()
        if claim is not None:
            out.append(claim)
    return out


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    bundle = resolve_bundle_dir(get_settings().artifacts_dir)
    manifest = json.loads((bundle / "manifest.json").read_text())
    split_test = json.loads((bundle / "split_report.json").read_text())["splits"]["test"]
    lines: list[str] = ["# Seed report (generated; contains dataset values, do not commit)", ""]
    with session_scope(app_engine()) as s:
        run = s.scalars(select(SeedRun).order_by(SeedRun.id.desc())).first()
        assert run is not None, "not seeded"
        decided = Claim.id.in_(
            select(Decision.claim_id)
        )  # history = claims with a (simulated) decision
        tiers = s.execute(
            select(Score.tier, decided, func.count())
            .join(Claim, Claim.id == Score.claim_id)
            .where(Score.is_current.is_(True))
            .group_by(Score.tier, decided)
        ).all()
        statuses = Counter(
            {
                st.value: c
                for st, c in s.execute(
                    select(Case.status, func.count()).group_by(Case.status)
                ).all()
            }
        )
        decisions = s.execute(
            select(Score.tier, Decision.outcome, func.count())
            .join(Score, (Score.claim_id == Decision.claim_id) & Score.is_current.is_(True))
            .group_by(Score.tier, Decision.outcome)
        ).all()
        feature_keys = {tuple(sorted(f.features)) for f in s.scalars(select(ClaimFeatures))}
        open_tasks = s.scalar(select(func.count(Task.id)))
        samples = [claim_record(s, c) for c in pick_samples(s, n)]
        try:
            with app_engine().connect() as conn:
                conn.execute(text("SELECT count(*) FROM truth.ground_truth"))
            app_denied = "NOT DENIED (problem!)"
        except ProgrammingError as exc:
            app_denied = str(exc.orig).splitlines()[0]
    with session_scope(truth_engine()) as t:
        gt_rows = t.scalar(select(func.count(GroundTruth.claim_id)))
        gt_fraud = t.scalar(
            select(func.count(GroundTruth.claim_id)).where(GroundTruth.fraud_found.is_(True))
        )

    lines += [
        "## Counts per tier (current scores)",
        "",
        "| Tier | History (decided) | Incoming | Total |",
        "|---|---|---|---|",
    ]
    table: dict[str, dict[bool, int]] = {}
    for tier, is_hist, c in tiers:
        table.setdefault(tier.value, {})[bool(is_hist)] = c
    for name in ("high", "medium", "low"):
        h, i = table.get(name, {}).get(True, 0), table.get(name, {}).get(False, 0)
        lines.append(f"| {name} | {h} | {i} | {h + i} |")
    lines += [
        "",
        f"Statuses: {dict(statuses)}; open tasks: {open_tasks}; held back for later arrival: {statuses.get('new', 0)}",
        "",
    ]
    lines += [
        "## Simulated decisions by tier (confirmed fraud comes from decisions, not ground truth)",
        "",
        "| Tier | Outcome | Claims |",
        "|---|---|---|",
    ]
    lines += [
        f"| {t.value} | {o.value} | {c} |"
        for t, o, c in sorted(decisions, key=lambda r: (r[0].value, r[1].value))
    ]
    lines += [
        "",
        "## Label isolation",
        "",
        f"- App role reading truth.ground_truth: `{app_denied}`",
        f"- Truth role: {gt_rows} labels, {gt_fraud} fraud; model's split report says {split_test['rows']} / {split_test['fraud']}",
        f"- Model inputs stored per claim: {len(feature_keys)} distinct key set(s); equal to the bundle's required inputs: "
        f"{feature_keys == {tuple(sorted(manifest['required_inputs']))}}",
        f"- Label-like keys in model inputs: {[k for keys in feature_keys for k in keys if 'fraud' in k.lower()]}",
        "",
        f"## {len(samples)} sample claims, all fields",
        "",
    ]
    for rec in samples:
        lines += [
            f"### {rec['claim']['claim_number']}",
            "",
            "```json",
            json.dumps(rec, indent=2, default=str),
            "```",
            "",
        ]
    out = Path(get_settings().seed_cache_dir).parent / "seed_report.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines[: lines.index(f"## {len(samples)} sample claims, all fields")]))
    print(f"Full report with {len(samples)} sample claims: {out}")


if __name__ == "__main__":
    main()
