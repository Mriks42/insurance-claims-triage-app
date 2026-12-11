"""Synthetic DISPLAY-ONLY fields for test-period claims: claim numbers, people, policies, dates, amounts.

Nothing here reaches the model (the scorer gets the original dataset inputs from claim_features),
and nothing here sees the fraud label: every entry point calls `assert_no_label` on its row.
All randomness comes from one seeded numpy Generator plus a seeded Faker, so a reseed is identical.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from faker import Faker

from triage_seed.dataset import assert_no_label

MAKE_DISPLAY = {
    "Accura": "Acura",
    "Mecedes": "Mercedes-Benz",
    "Nisson": "Nissan",
    "Porche": "Porsche",
    "VW": "Volkswagen",
}
# Car models by make AND category, so a "utility vehicle" is an SUV or truck, not a sedan.
MODELS: dict[str, dict[str, list[str]]] = {
    "Accura": {
        "Sedan": ["Integra", "TL", "Legend"],
        "Sport": ["NSX", "Integra Type R"],
        "Utility": ["SLX", "MDX"],
    },
    "BMW": {"Sedan": ["325i", "525i", "740i"], "Sport": ["M3", "Z3"], "Utility": ["X5"]},
    "Chevrolet": {
        "Sedan": ["Malibu", "Lumina", "Cavalier"],
        "Sport": ["Camaro", "Corvette"],
        "Utility": ["Blazer", "Tahoe", "Silverado"],
    },
    "Dodge": {
        "Sedan": ["Intrepid", "Neon", "Stratus"],
        "Sport": ["Viper", "Avenger"],
        "Utility": ["Durango", "Ram 1500", "Dakota"],
    },
    "Ferrari": {"Sedan": ["456 GT"], "Sport": ["F355", "550 Maranello"], "Utility": ["456 GT"]},
    "Ford": {
        "Sedan": ["Taurus", "Contour", "Crown Victoria"],
        "Sport": ["Mustang", "Probe"],
        "Utility": ["Explorer", "F-150", "Expedition"],
    },
    "Honda": {
        "Sedan": ["Accord", "Civic"],
        "Sport": ["Prelude", "del Sol"],
        "Utility": ["CR-V", "Passport"],
    },
    "Jaguar": {"Sedan": ["XJ6", "XJ8"], "Sport": ["XK8", "XJS"], "Utility": ["XJ6"]},
    "Lexus": {
        "Sedan": ["ES 300", "LS 400", "GS 300"],
        "Sport": ["SC 400"],
        "Utility": ["LX 450", "RX 300"],
    },
    "Mazda": {
        "Sedan": ["626", "Protegé", "Millenia"],
        "Sport": ["MX-5 Miata", "RX-7"],
        "Utility": ["Navajo", "B4000"],
    },
    "Mecedes": {
        "Sedan": ["C220", "E320", "S500"],
        "Sport": ["SL500", "SLK230"],
        "Utility": ["ML320"],
    },
    "Mercury": {
        "Sedan": ["Sable", "Grand Marquis"],
        "Sport": ["Cougar"],
        "Utility": ["Mountaineer", "Villager"],
    },
    "Nisson": {
        "Sedan": ["Altima", "Maxima", "Sentra"],
        "Sport": ["300ZX", "240SX"],
        "Utility": ["Pathfinder", "Frontier"],
    },
    "Pontiac": {
        "Sedan": ["Grand Am", "Bonneville", "Grand Prix"],
        "Sport": ["Firebird", "Trans Am"],
        "Utility": ["Montana", "Aztek"],
    },
    "Porche": {"Sedan": ["928"], "Sport": ["911", "Boxster"], "Utility": ["Cayenne"]},
    "Saab": {"Sedan": ["9000", "9-5"], "Sport": ["900 Turbo"], "Utility": ["9-5 Wagon"]},
    "Saturn": {"Sedan": ["SL", "LS"], "Sport": ["SC"], "Utility": ["VUE"]},
    "Toyota": {
        "Sedan": ["Camry", "Corolla", "Avalon"],
        "Sport": ["Celica", "Supra"],
        "Utility": ["4Runner", "Tacoma", "Land Cruiser"],
    },
    "VW": {"Sedan": ["Jetta", "Passat"], "Sport": ["Golf GTI", "Corrado"], "Utility": ["EuroVan"]},
}
URBAN_CITIES = [
    ("Phoenix", "AZ"),
    ("Los Angeles", "CA"),
    ("San Diego", "CA"),
    ("San Jose", "CA"),
    ("Denver", "CO"),
    ("Jacksonville", "FL"),
    ("Miami", "FL"),
    ("Atlanta", "GA"),
    ("Chicago", "IL"),
    ("Indianapolis", "IN"),
    ("Boston", "MA"),
    ("Baltimore", "MD"),
    ("Detroit", "MI"),
    ("Minneapolis", "MN"),
    ("Kansas City", "MO"),
    ("Charlotte", "NC"),
    ("Las Vegas", "NV"),
    ("New York", "NY"),
    ("Columbus", "OH"),
    ("Portland", "OR"),
    ("Philadelphia", "PA"),
    ("Nashville", "TN"),
    ("Dallas", "TX"),
    ("Houston", "TX"),
    ("San Antonio", "TX"),
    ("Austin", "TX"),
    ("Seattle", "WA"),
    ("Milwaukee", "WI"),
]
PRICE_BANDS = {
    "less than 20000": (8_000, 19_500),
    "20000 to 29000": (20_000, 29_000),
    "30000 to 39000": (30_000, 39_000),
    "40000 to 59000": (40_000, 59_000),
    "60000 to 69000": (60_000, 69_000),
    "more than 69000": (70_000, 120_000),
}
VEHICLE_AGE = {
    "new": (0, 1),
    "2 years": (2, 2),
    "3 years": (3, 3),
    "4 years": (4, 4),
    "5 years": (5, 5),
    "6 years": (6, 6),
    "7 years": (7, 7),
    "more than 7": (8, 12),
}
POLICY_DAYS = {
    "1 to 7": (1, 7),
    "8 to 15": (8, 15),
    "15 to 30": (15, 30),
    "more than 30": (31, 2000),
}
ADDRESS_DAYS = {
    "under 6 months": (14, 180),
    "1 year": (181, 365),
    "2 to 3 years": (730, 1095),
    "4 to 8 years": (1460, 2920),
}
PAST_CLAIMS = {"none": (0, 0), "1": (1, 1), "2 to 4": (2, 4), "more than 4": (5, 8)}
CARS = {
    "1 vehicle": (1, 1),
    "2 vehicles": (2, 2),
    "3 to 4": (3, 4),
    "5 to 8": (5, 8),
    "more than 8": (9, 12),
}
AREA_CODES = ["212", "312", "415", "512", "602", "617", "702", "713", "305", "404", "206", "303"]
DAMAGE_SHAPE = {"Liability": (2.0, 14.0), "Collision": (2.0, 9.0), "All Perils": (2.0, 7.0)}
CATEGORY_FACTOR = {"Sedan": 1.0, "Sport": 1.2, "Utility": 1.1}


def _uniform_int(rng: np.random.Generator, lo: int, hi: int) -> int:
    return int(rng.integers(lo, hi + 1))


def _in_band(days: int, band: str) -> bool:
    if band == "none":
        return False
    lo, hi = POLICY_DAYS[band]
    return lo <= days <= (hi if band != "more than 30" else 10**6)


# --- dates ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DatePlan:
    shift_days: int  # whole weeks, so weekdays, order and gaps are preserved
    anchor_original: dt.date  # 97.5th percentile of test-period filing dates
    today: dt.date


def plan_dates(
    filed_dates: list[dt.date], today: dt.date, anchor_quantile: float = 0.975
) -> DatePlan:
    """Shift by whole weeks so the 97.5th-percentile filing date lands on today (plan Q4)."""
    ordinals = np.array(sorted(d.toordinal() for d in filed_dates))
    anchor = dt.date.fromordinal(int(np.quantile(ordinals, anchor_quantile, method="lower")))
    weeks = math.floor((today - anchor).days / 7)
    return DatePlan(shift_days=7 * weeks, anchor_original=anchor, today=today)


def shifted(d: dt.date, plan: DatePlan) -> dt.date:
    return d + dt.timedelta(days=plan.shift_days)


def business_time(day: dt.date, rng: np.random.Generator) -> dt.datetime:
    """A plausible filing time: 13:00–23:00 UTC (US business hours)."""
    minutes = _uniform_int(rng, 13 * 60, 23 * 60 - 1)
    return dt.datetime.combine(day, dt.time(minutes // 60, minutes % 60), tzinfo=dt.UTC)


# --- people and policies -------------------------------------------------------------------------
def make_claimant(
    row: dict[str, Any], accident_date: dt.date, rng: np.random.Generator, fake: Faker
) -> dict[str, Any]:
    assert_no_label(row)
    # names are drawn independently of Sex and MaritalStatus, which the product doesn't store
    first, last = fake.first_name(), fake.last_name()
    age = row.get("Age")
    dob = None
    if age:  # 0 / missing means "not recorded"
        dob = accident_date - dt.timedelta(days=int(age) * 365 + _uniform_int(rng, 0, 364))
    return {
        "full_name": f"{first} {last}",
        "email": f"{first}.{last}{_uniform_int(rng, 1, 99)}@example.com".lower().replace(" ", ""),
        "phone": f"({AREA_CODES[_uniform_int(rng, 0, len(AREA_CODES) - 1)]}) 555-01{_uniform_int(rng, 0, 99):02d}",
        "address_line1": fake.street_address(),
        "city": fake.city(),
        "state": fake.state_abbr(include_territories=False),
        "postal_code": fake.zipcode(),
        "date_of_birth": dob,
    }


def make_policy(
    row: dict[str, Any],
    accident_date: dt.date,
    filed_date: dt.date,
    rng: np.random.Generator,
    used_numbers: set[str],
) -> tuple[dict[str, Any], bool]:
    """Policy record consistent with the dataset bands. Returns (policy, had_band_conflict)."""
    assert_no_label(row)
    while True:  # synthetic policy number, unrelated to the dataset's PolicyNumber
        number = f"POL-{_uniform_int(rng, 10_000_000, 99_999_999)}"
        if number not in used_numbers:
            used_numbers.add(number)
            break
    acc_band, clm_band = row["Days_Policy_Accident"], row["Days_Policy_Claim"]
    start, conflict = None, False
    if acc_band != "none":
        lo, hi = POLICY_DAYS[acc_band]
        for _ in range(60):
            candidate = accident_date - dt.timedelta(days=_uniform_int(rng, lo, hi))
            if clm_band == "none" or _in_band((filed_date - candidate).days, clm_band):
                start = candidate
                break
        if start is None:  # bands can disagree with the rebuilt dates; keep the accident band
            start = accident_date - dt.timedelta(days=_uniform_int(rng, lo, hi))
            conflict = True
    a_lo, a_hi = VEHICLE_AGE[row["AgeOfVehicle"]]
    p_lo, p_hi = PRICE_BANDS[row["VehiclePrice"]]
    address_band = row["AddressChange_Claim"]
    address_changed = None
    if address_band in ADDRESS_DAYS:
        lo, hi = ADDRESS_DAYS[address_band]
        address_changed = filed_date - dt.timedelta(days=_uniform_int(rng, lo, hi))
    make = row["Make"]
    by_category = MODELS.get(make, {})
    models = by_category.get(row["VehicleCategory"]) or next(iter(by_category.values()), ["Sedan"])
    return (
        {
            "policy_number": number,
            "start_date": start,
            "coverage": row["BasePolicy"],
            "vehicle_make": make,
            "vehicle_make_display": MAKE_DISPLAY.get(make, make),
            "vehicle_model": models[_uniform_int(rng, 0, len(models) - 1)],
            "vehicle_year": accident_date.year - _uniform_int(rng, a_lo, a_hi),
            "vehicle_category": row["VehicleCategory"],
            "vehicle_price_band": row["VehiclePrice"],
            "vehicle_value": int(round(_uniform_int(rng, p_lo, p_hi) / 500) * 500),
            "vehicle_age_band": row["AgeOfVehicle"],
            "deductible": int(row["Deductible"]),
            "agent_type": row["AgentType"],
            "number_of_cars": _uniform_int(rng, *CARS[row["NumberOfCars"]]),
            "number_of_cars_band": row["NumberOfCars"],
            "address_changed_on": address_changed,
            "address_change_band": address_band,
            "past_claims_count": _uniform_int(rng, *PAST_CLAIMS[row["PastNumberOfClaims"]]),
            "past_claims_band": row["PastNumberOfClaims"],
        },
        conflict,
    )


def accident_location(
    row: dict[str, Any], rng: np.random.Generator, fake: Faker
) -> tuple[str, str]:
    assert_no_label(row)
    if row["AccidentArea"] == "Urban":
        return URBAN_CITIES[_uniform_int(rng, 0, len(URBAN_CITIES) - 1)]
    return fake.city(), fake.state_abbr(include_territories=False)


def claim_amount(
    vehicle_value: int, coverage: str, category: str, deductible: int, rng: np.random.Generator
) -> float:
    """Plausible amount from vehicle value, cover and category. Takes no label, by construction."""
    a, b = DAMAGE_SHAPE[coverage]
    amount = vehicle_value * float(rng.beta(a, b)) * CATEGORY_FACTOR.get(category, 1.0)
    amount = min(max(amount, deductible + 150), 0.85 * vehicle_value)
    return float(round(amount / 10) * 10)


def claim_source(rng: np.random.Generator) -> str:
    """Synthetic intake channel for seeded claims (65% web, 35% phone), independent of the label."""
    return "web" if rng.random() < 0.65 else "phone"
