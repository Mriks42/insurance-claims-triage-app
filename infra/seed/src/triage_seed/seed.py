"""Seed the app with the test-period claims: `python -m triage_seed.seed [--reset] [--templates]`.

1. Load ONLY test-period claims; check the count and fraud rate against the model's split report.
2. Build display-only fields (people, policies, shifted dates, amounts, descriptions). No labels.
3. Write claims, cases and the original model inputs (claim_features) with the app role, and the
   labels into truth.ground_truth with the truth role.
4. Score every claim through the scorer, save the score distribution as the deployment reference
   (no labels) so tiers land near 5/15/80, then score again against that reference.
5. The newest claims filed after "today" are held back and released by the worker over time.
6. Simulate past outcomes (oldest 70%) and some work in progress on the incoming queue.
Idempotent: does nothing if a seed run already exists, unless --reset.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from claims_core import jobs
from claims_core.audit import record
from claims_core.db import app_engine, engine_for, session_scope, truth_engine
from claims_core.enums import ActorType, CaseStatus, ClaimSource, Fault, Role, Tier
from claims_core.models import (
    Base,
    Case,
    Claim,
    Claimant,
    ClaimFeatures,
    GroundTruth,
    Policy,
    ScoreReference,
    SeedRun,
    User,
)
from claims_core.scorer_client import reload_reference, score
from claims_core.scoring import SLA_DAYS, store_score
from claims_core.security import hash_password
from claims_core.settings import get_settings
from faker import Faker
from model_runtime import resolve_bundle_dir
from sqlalchemy import func, select, text

from triage_seed.dataset import load_test_period
from triage_seed.descriptions import DescriptionInput, generate_descriptions
from triage_seed.simulate import simulate_history, simulate_in_flight
from triage_seed.synth import (
    accident_location,
    business_time,
    claim_amount,
    claim_source,
    make_claimant,
    make_policy,
    plan_dates,
    shifted,
)

log = logging.getLogger("triage_seed")
SEED = 42
HISTORY_SHARE = 0.70
TIER_SHARES = {"high": 0.05, "medium": 0.15}
TEAM = [
    ("Dana Reyes", "dana.reyes@example.com", Role.ADJUSTER, True),
    ("Jordan Lee", "jordan.lee@example.com", Role.ADJUSTER, False),
    ("Maya Chen", "maya.chen@example.com", Role.ADJUSTER, False),
    ("Chris Novak", "chris.novak@example.com", Role.ADJUSTER, False),
    ("Sam Okafor", "sam.okafor@example.com", Role.INVESTIGATOR, True),
    ("Ravi Patel", "ravi.patel@example.com", Role.INVESTIGATOR, False),
    ("Priya Natarajan", "priya.natarajan@example.com", Role.SUPERVISOR, True),
]


def reset_database() -> None:
    url = get_settings().owner_database_url
    if not url:
        raise SystemExit("--reset needs OWNER_DATABASE_URL")
    # guideline passages are reference data maintained by the worker, not seed data: keep them
    tables = [t.fullname for t in Base.metadata.sorted_tables if t.name != "guideline_chunks"]
    with engine_for(url).begin() as conn:
        conn.execute(text(f"TRUNCATE {', '.join(tables)} RESTART IDENTITY CASCADE"))
    log.info("Emptied %d tables", len(tables))


def create_team(session: Any) -> list[User]:
    password = os.environ.get("DEMO_PASSWORD", "demo")
    users = []
    for name, email, role, is_demo in TEAM:
        u = User(
            email=email,
            full_name=name,
            role=role,
            is_demo=is_demo,
            can_login=is_demo,
            password_hash=hash_password(password) if is_demo else None,
        )
        session.add(u)
        users.append(u)
    session.flush()
    return users


def run(*, templates: bool = False) -> dict[str, Any]:
    settings = get_settings()
    if templates:
        settings = settings.model_copy(update={"llm_provider": "template"})
    bundle_dir = resolve_bundle_dir(settings.artifacts_dir)
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    required = manifest["required_inputs"]

    with session_scope(app_engine()) as s:
        if s.scalar(select(func.count(SeedRun.id))):
            log.info("Already seeded; nothing to do (use --reset to reseed)")
            return {"skipped": True}

    data = load_test_period(Path(settings.seed_data_path), bundle_dir)
    log.info(
        "Test period: %d claims (%d fraud), matching the split report",
        len(data.rows),
        sum(data.labels.values()),
    )
    rng = np.random.default_rng(SEED)
    fake = Faker("en_US")
    fake.seed_instance(SEED)
    now = dt.datetime.now(dt.UTC).replace(microsecond=0)
    plan = plan_dates([r["filed_date"] for r in data.rows], now.date())
    n_hist = round(HISTORY_SHARE * len(data.rows))
    interval = dt.timedelta(minutes=settings.arrival_interval_minutes)

    # ---- build every claim's synthetic fields (rows carry no label) -------------------------------
    built: list[dict[str, Any]] = []
    used_numbers: set[str] = set()
    conflicts = 0
    arrivals = 0
    for i, row in enumerate(data.rows):
        gap = int(row["claim_gap_days"])
        filed_day = shifted(row["filed_date"], plan)
        is_arrival = filed_day > plan.today
        if is_arrival:
            arrivals += 1
            filed_at = now + interval * arrivals
            accident = filed_at.date() - dt.timedelta(days=gap)
        else:
            filed_at = business_time(filed_day, rng)
            # claims "filed today" can't be later than now (no extra random draws, so the rest is unchanged)
            filed_at = min(filed_at, now - dt.timedelta(minutes=5 + i % 50))
            accident = shifted(row["accident_date"], plan)
        claimant = make_claimant(row, accident, rng, fake)
        policy, conflict = make_policy(row, accident, filed_at.date(), rng, used_numbers)
        conflicts += conflict
        city, state = accident_location(row, rng, fake)
        built.append(
            {
                "row": row,
                "history": i < n_hist,
                "arrival": is_arrival,
                "claim_number": f"CLM-{filed_at.year}-{4001 + i:06d}",
                "filed_at": filed_at,
                "accident": accident,
                "claimant": claimant,
                "policy": policy,
                "city": city,
                "state": state,
                "amount": claim_amount(
                    policy["vehicle_value"],
                    policy["coverage"],
                    policy["vehicle_category"],
                    policy["deductible"],
                    rng,
                ),
                "source": claim_source(rng),
                "features": {k: row[k] for k in required},
                "description_input": DescriptionInput(
                    accident_area=row["AccidentArea"].lower(),
                    city=city,
                    state=state,
                    accident_weekday=accident.strftime("%A"),
                    fault="policy_holder" if row["Fault"] == "Policy Holder" else "third_party",
                    police_report_filed=row["PoliceReportFiled"] == "Yes",
                    witness_present=row["WitnessPresent"] == "Yes",
                    vehicle_year=policy["vehicle_year"],
                    vehicle_make=policy["vehicle_make_display"],
                    vehicle_model=policy["vehicle_model"],
                    vehicle_category=policy["vehicle_category"],
                    coverage=policy["coverage"],
                ),
            }
        )
    history_cutoff = built[n_hist - 1]["filed_at"]
    descriptions = generate_descriptions([b["description_input"] for b in built], settings)

    # ---- write claims with the app role -------------------------------------------------------------
    with session_scope(app_engine()) as s:
        create_team(s)
        for b, (desc, desc_by) in zip(built, descriptions, strict=True):
            row = b["row"]
            claimant_row = Claimant(**b["claimant"])
            s.add(claimant_row)
            s.flush()
            policy_row = Policy(claimant_id=claimant_row.id, **b["policy"])
            s.add(policy_row)
            s.flush()
            claim = Claim(
                claim_number=b["claim_number"],
                claimant_id=claimant_row.id,
                policy_id=policy_row.id,
                source=ClaimSource(b["source"]),
                accident_date=b["accident"],
                filed_at=b["filed_at"],
                accident_city=b["city"],
                accident_state=b["state"],
                accident_area=row["AccidentArea"],
                description=desc,
                description_generated_by=desc_by,
                fault=Fault.POLICY_HOLDER if row["Fault"] == "Policy Holder" else Fault.THIRD_PARTY,
                police_report_filed=row["PoliceReportFiled"] == "Yes",
                witness_present=row["WitnessPresent"] == "Yes",
                injuries_reported=None,
                claim_amount=b["amount"],
                is_seeded=True,
            )
            s.add(claim)
            s.flush()
            s.add(
                ClaimFeatures(
                    claim_id=claim.id,
                    features=b["features"],
                    feature_sources={k: "dataset" for k in b["features"]},
                )
            )
            s.add(
                Case(claim_id=claim.id, status=CaseStatus.NEW, opened_at=b["filed_at"], priority=3)
            )
            b["claim_id"] = claim.id
            if not b["arrival"]:
                record(
                    s,
                    "claim.filed",
                    claim_id=claim.id,
                    actor_type=ActorType.SYSTEM,
                    details={"source": b["source"]},
                    at=b["filed_at"],
                )

    # ---- labels with the truth role (the only code path that touches them) --------------------------
    with session_scope(truth_engine()) as s:
        for b in built:
            s.add(
                GroundTruth(
                    claim_id=b["claim_id"],
                    fraud_found=data.labels[int(b["row"]["PolicyNumber"])],
                    dataset_row_id=int(b["row"]["PolicyNumber"]),
                )
            )
    labels_written = len(built)

    # ---- score: build the deployment reference, then score against it -------------------------------
    first = score([(b["claim_id"], b["features"]) for b in built])
    failed = [r for r in first["results"] if not r["ok"]]
    if failed:
        raise RuntimeError(f"{len(failed)} claims failed to score, e.g. {failed[0]['error']}")
    margins = sorted(float(r["raw_score"]) for r in first["results"])
    with session_scope(app_engine()) as s:
        ref = ScoreReference(
            model_version=first["model_version"],
            source="seeded test-period claims (scores only, no labels)",
            claims_count=len(margins),
            margins=margins,
            thresholds={
                "target_shares": TIER_SHARES,
                "high": float(np.quantile(margins, 1 - TIER_SHARES["high"])),
                "medium": float(
                    np.quantile(margins, 1 - TIER_SHARES["high"] - TIER_SHARES["medium"])
                ),
            },
        )
        s.add(ref)
        s.flush()
        reference_id = ref.id
    reloaded = reload_reference()
    if reloaded["tier_basis"] != "deployment_reference":
        raise RuntimeError(f"Scorer did not pick up the reference: {reloaded}")
    visible = [b for b in built if not b["arrival"]]
    second = score([(b["claim_id"], b["features"]) for b in visible])
    by_id = {r["id"]: r for r in second["results"]}
    with session_scope(app_engine()) as s:
        for b in visible:
            result = by_id[b["claim_id"]]
            at = b["filed_at"] + dt.timedelta(minutes=1)
            store_score(s, b["claim_id"], result, at=at)
            case = s.scalars(select(Case).where(Case.claim_id == b["claim_id"])).one()
            case.status = CaseStatus.SCORED
            case.sla_due_at = b["filed_at"] + dt.timedelta(days=SLA_DAYS[Tier(result["tier"])])
            b["tier"] = result["tier"]
        for b in built:
            if b["arrival"]:  # released into the queue by the worker at its filing time
                jobs.enqueue(
                    s,
                    "score_claim",
                    {"claim_id": b["claim_id"], "arrival": True},
                    run_after=b["filed_at"],
                )

    # ---- simulated history and work in progress -----------------------------------------------------
    with session_scope(truth_engine()) as s:
        history_counts = simulate_history(
            s, history_cutoff, now, claim_ids=[b["claim_id"] for b in built if b["history"]]
        )
    with session_scope(app_engine()) as s:
        flight_counts = simulate_in_flight(
            s, history_cutoff, now, claim_ids=[b["claim_id"] for b in built if not b["history"]]
        )

    # investigation briefs for the open queue (the worker writes them; past claims get one on demand)
    with session_scope(app_engine()) as s:
        for b in built:
            if not b["history"] and not b["arrival"]:
                jobs.enqueue(s, "generate_brief", {"claim_id": b["claim_id"]})

    tiers = Counter(
        (("history" if b["history"] else "incoming"), b.get("tier", "arriving")) for b in built
    )
    summary = {
        "test_period_claims": len(built),
        "test_period_fraud": sum(data.labels.values()),
        "labels_written": labels_written,
        "history": n_hist,
        "incoming_visible": len(visible) - n_hist,
        "arriving_later": arrivals,
        "tiers": {f"{k[0]}:{k[1]}": v for k, v in sorted(tiers.items())},
        "history_outcomes": dict(history_counts),
        "in_flight": dict(flight_counts),
        "policy_band_conflicts": conflicts,
        "descriptions_by": dict(Counter(by for _, by in descriptions)),
        "date_shift_days": plan.shift_days,
        "anchor_original": plan.anchor_original.isoformat(),
        "reference_id": reference_id,
        "model_version": first["model_version"],
    }
    with session_scope(app_engine()) as s:
        s.add(
            SeedRun(
                data_sha256=data.data_sha256,
                model_version=first["model_version"],
                date_shift_days=plan.shift_days,
                counts=summary,
                notes={
                    "history_cutoff": history_cutoff.isoformat(),
                    "seeded_at": now.isoformat(),
                    "arrival_interval_minutes": settings.arrival_interval_minutes,
                    "simulated": "history outcomes and in-flight work are simulated",
                },
            )
        )
    log.info("Seed complete: %s", json.dumps(summary, indent=2, default=str))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Seed the Insurance Claims Triage App")
    parser.add_argument(
        "--reset", action="store_true", help="empty every table first (needs OWNER_DATABASE_URL)"
    )
    parser.add_argument(
        "--templates", action="store_true", help="use template descriptions, no LLM calls"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.reset:
        reset_database()
    run(templates=args.templates)


if __name__ == "__main__":
    main()
