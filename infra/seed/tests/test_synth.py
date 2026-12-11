"""Synthetic display fields are deterministic and consistent with the dataset bands."""

from __future__ import annotations

import datetime as dt

import numpy as np
from faker import Faker
from triage_seed import synth


def _policy(row: dict, seed: int = 0) -> dict:
    p, _ = synth.make_policy(
        row, dt.date(2026, 3, 10), dt.date(2026, 3, 14), np.random.default_rng(seed), set()
    )
    return p


def test_date_plan_shifts_whole_weeks_and_lands_the_anchor_on_or_before_today() -> None:
    days = [dt.date(1996, 7, 1) + dt.timedelta(days=i) for i in range(200)]
    today = dt.date(2026, 12, 10)
    plan = synth.plan_dates(days, today)
    assert plan.shift_days % 7 == 0
    assert synth.shifted(plan.anchor_original, plan) <= today
    assert (today - synth.shifted(plan.anchor_original, plan)).days < 7
    assert synth.shifted(days[0], plan).weekday() == days[0].weekday()  # weekdays preserved


def test_policy_matches_the_dataset_bands(row: dict) -> None:
    p = _policy(
        {
            **row,
            "Days_Policy_Accident": "1 to 7",
            "Days_Policy_Claim": "8 to 15",
            "AddressChange_Claim": "under 6 months",
            "VehiclePrice": "more than 69000",
        }
    )
    assert 1 <= (dt.date(2026, 3, 10) - p["start_date"]).days <= 7
    assert 14 <= (dt.date(2026, 3, 14) - p["address_changed_on"]).days <= 180
    assert 70_000 <= p["vehicle_value"] <= 120_000
    assert (
        p["policy_number"].startswith("POL-") and str(row["PolicyNumber"]) not in p["policy_number"]
    )


def test_missing_policy_start_stays_missing(row: dict) -> None:
    assert _policy({**row, "Days_Policy_Accident": "none"})["start_date"] is None


def test_generation_is_deterministic(row: dict) -> None:
    a, b = _policy(row, seed=5), _policy(row, seed=5)
    assert a == b
    fa, fb = Faker(), Faker()
    fa.seed_instance(1)
    fb.seed_instance(1)
    ca = synth.make_claimant(row, dt.date(2026, 3, 10), np.random.default_rng(1), fa)
    cb = synth.make_claimant(row, dt.date(2026, 3, 10), np.random.default_rng(1), fb)
    assert ca == cb
    assert "555-01" in ca["phone"]  # fictional number range
    assert ca["email"].endswith("@example.com")


def test_claim_amount_is_plausible() -> None:
    rng = np.random.default_rng(0)
    amounts = [synth.claim_amount(25_000, "Collision", "Sedan", 400, rng) for _ in range(500)]
    assert min(amounts) >= 550 and max(amounts) <= 0.85 * 25_000
    assert all(a % 10 == 0 for a in amounts)


def test_car_model_matches_the_vehicle_category(row: dict) -> None:
    utility = _policy({**row, "Make": "Toyota", "VehicleCategory": "Utility"})
    sport = _policy({**row, "Make": "Toyota", "VehicleCategory": "Sport"})
    assert utility["vehicle_model"] in synth.MODELS["Toyota"]["Utility"]
    assert sport["vehicle_model"] in synth.MODELS["Toyota"]["Sport"]
    for make, cats in synth.MODELS.items():
        assert set(cats) == {"Sedan", "Sport", "Utility"}, make
