"""Model features: which columns go in, how they are encoded, and their plain-English sentences.

Rule from the brief: a feature is only in the model if an adjuster would understand a
sentence about it. Every shipped feature has a reason template (checked by tests).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from model_runtime import Encoder, FeatureSpec, column_slug

from ml.data import CATEGORIES, MONTHS, WEEKDAYS

# --- exclusion lists -------------------------------------------------------------------
ALWAYS_EXCLUDED = ("PolicyNumber", "RepNumber", "Year")  # row ID (leak), processing ID, year
CALENDAR = (
    "Month",
    "WeekOfMonth",
    "DayOfWeek",
    "MonthClaimed",
    "WeekOfMonthClaimed",
    "DayOfWeekClaimed",
)
PROTECTED = ("Sex", "MaritalStatus")  # fairness audit only
# Age is also kept out of the model and used only for the fairness audit. Decided on 2026-12-10 after
# the M1 fairness review, overriding the M0 rule (keep Age if it adds >= 0.01 PR-AUC): its effect was
# jagged noise, "age not recorded" was badly over-referred, and age-based reasons can't be defended.
EXCLUDED_BY_DECISION = ("Age",)
REDUNDANT = ("PolicyType", "AgeOfPolicyHolder")
NOT_KNOWN_AT_FILING = ("NumberOfSuppliments",)
NO_SENTENCE = ("DriverRating",)  # 1–4 code with no documented meaning

CANDIDATE_FEATURES: tuple[str, ...] = (
    "Fault",
    "BasePolicy",
    "VehicleCategory",
    "VehiclePrice",
    "Make",
    "AgeOfVehicle",
    "Deductible",
    "Days_Policy_Accident",
    "Days_Policy_Claim",
    "PastNumberOfClaims",
    "AddressChange_Claim",
    "NumberOfCars",
    "AgentType",
    "PoliceReportFiled",
    "WitnessPresent",
    "AccidentArea",
    "claim_gap_days",
)

# Derived yes/no flags that mirror guideline red flags. Each reads as one reason, and the
# runtime computes it from the raw inputs, so training and serving can't disagree.
FLAGS: dict[str, dict[str, Any]] = {
    "policy_under_30_days": {
        "rule": {
            "any": [
                {"feature": "Days_Policy_Accident", "in": ["1 to 7", "8 to 15", "15 to 30"]},
                {"feature": "Days_Policy_Claim", "in": ["1 to 7", "8 to 15", "15 to 30"]},
            ]
        },
        "yes": "Accident or claim within 30 days of the policy starting",
        "no": "Policy was more than 30 days old at the accident and the claim",
    },
    "recent_address_change": {
        "rule": {"feature": "AddressChange_Claim", "in": ["under 6 months", "1 year"]},
        "yes": "Address changed within a year before the claim",
        "no": "No address change in the year before the claim",
    },
    "at_fault_no_police_report": {
        "rule": {
            "all": [
                {"feature": "Fault", "in": ["Policy Holder"]},
                {"feature": "PoliceReportFiled", "in": ["No"]},
            ]
        },
        "yes": "Policyholder at fault with no police report filed",
        "no": "Not an at-fault claim without a police report",
    },
    "high_value_liability_only": {
        "rule": {
            "all": [
                {"feature": "VehiclePrice", "in": ["60000 to 69000", "more than 69000"]},
                {"feature": "BasePolicy", "in": ["Liability"]},
            ]
        },
        "yes": "Vehicle valued over $60,000 with liability-only cover",
        "no": "Not a high-value vehicle on liability-only cover",
    },
}
FLAG_NAMES: tuple[str, ...] = tuple(FLAGS)

MAKE_DISPLAY = {
    "Accura": "Acura",
    "Mecedes": "Mercedes-Benz",
    "Nisson": "Nissan",
    "Porche": "Porsche",
    "VW": "Volkswagen",
}

# --- encoding definitions ------------------------------------------------------------------
BINARY = {
    "Fault": ("Policy Holder", "Third Party"),
    "AgentType": ("External", "Internal"),
    "PoliceReportFiled": ("Yes", "No"),
    "WitnessPresent": ("Yes", "No"),
    "AccidentArea": ("Rural", "Urban"),
    "Sex": ("Male", "Female"),
}
ORDINAL = {
    "VehiclePrice": CATEGORIES["VehiclePrice"],
    "AgeOfVehicle": CATEGORIES["AgeOfVehicle"],
    "Days_Policy_Accident": CATEGORIES["Days_Policy_Accident"],
    "Days_Policy_Claim": CATEGORIES["Days_Policy_Claim"],
    "PastNumberOfClaims": CATEGORIES["PastNumberOfClaims"],
    "AddressChange_Claim": CATEGORIES["AddressChange_Claim"],
    "NumberOfCars": CATEGORIES["NumberOfCars"],
    "NumberOfSuppliments": CATEGORIES["NumberOfSuppliments"],
    "Month": MONTHS,
    "MonthClaimed": MONTHS,
    "DayOfWeek": WEEKDAYS,
    "DayOfWeekClaimed": WEEKDAYS,
}
ONEHOT = {
    "BasePolicy": CATEGORIES["BasePolicy"],
    "VehicleCategory": CATEGORIES["VehicleCategory"],
    "MaritalStatus": CATEGORIES["MaritalStatus"],
}
NUMERIC: dict[str, dict[str, Any]] = {
    "Deductible": {"allow_missing": False},
    "Age": {"allow_missing": True, "missing_values": [0.0]},
    "claim_gap_days": {"allow_missing": False},
    "WeekOfMonth": {"allow_missing": False},
    "WeekOfMonthClaimed": {"allow_missing": False},
}

# --- plain-English sentences -----------------------------------------------------------------
REASONS: dict[str, dict[str, Any]] = {
    "Fault": {
        "values": {
            "Policy Holder": "Policyholder was at fault",
            "Third Party": "Other driver was at fault",
        }
    },
    "BasePolicy": {
        "values": {
            "All Perils": "All-perils (comprehensive) policy",
            "Collision": "Collision policy",
            "Liability": "Liability-only policy",
        }
    },
    "VehicleCategory": {
        "values": {
            "Sedan": "Vehicle is a sedan",
            "Sport": "Vehicle is a sports car",
            "Utility": "Vehicle is a utility vehicle (SUV or truck)",
        }
    },
    "VehiclePrice": {
        "values": {
            "less than 20000": "Vehicle valued under $20,000",
            "20000 to 29000": "Vehicle valued $20,000 to $29,000",
            "30000 to 39000": "Vehicle valued $30,000 to $39,000",
            "40000 to 59000": "Vehicle valued $40,000 to $59,000",
            "60000 to 69000": "Vehicle valued $60,000 to $69,000",
            "more than 69000": "Vehicle valued over $69,000",
        }
    },
    "Make": {"values": {}, "default": "Less common vehicle make ({display})"},
    "AgeOfVehicle": {
        "values": {
            "new": "Vehicle is new",
            "2 years": "Vehicle is 2 years old",
            "3 years": "Vehicle is 3 years old",
            "4 years": "Vehicle is 4 years old",
            "5 years": "Vehicle is 5 years old",
            "6 years": "Vehicle is 6 years old",
            "7 years": "Vehicle is 7 years old",
            "more than 7": "Vehicle is more than 7 years old",
        }
    },
    "Deductible": {
        "ranges": [
            {"max": 400, "text": "Lower deductible than most policies (${value})"},
            {"min": 400, "max": 401, "text": "Standard $400 deductible"},
            {"min": 401, "text": "Higher deductible than most policies (${value})"},
        ],
        "missing": "Deductible not on record",
    },
    "Days_Policy_Accident": {
        "values": {
            "none": "Policy start date is not on record",
            "1 to 7": "Accident happened within 7 days of the policy starting",
            "8 to 15": "Accident happened 8 to 15 days after the policy started",
            "15 to 30": "Accident happened 15 to 30 days after the policy started",
            "more than 30": "Accident happened more than 30 days after the policy started",
        }
    },
    "Days_Policy_Claim": {
        "values": {
            "none": "Policy start date is not on record",
            "1 to 7": "Claim filed within 7 days of the policy starting",
            "8 to 15": "Claim filed 8 to 15 days after the policy started",
            "15 to 30": "Claim filed 15 to 30 days after the policy started",
            "more than 30": "Claim filed more than 30 days after the policy started",
        }
    },
    "PastNumberOfClaims": {
        "values": {
            "none": "No previous claims on record",
            "1": "One previous claim on record",
            "2 to 4": "2 to 4 previous claims on record",
            "more than 4": "More than 4 previous claims on record",
        }
    },
    "AddressChange_Claim": {
        "values": {
            "under 6 months": "Address changed less than 6 months before the claim",
            "1 year": "Address changed about a year before the claim",
            "2 to 3 years": "Address changed 2 to 3 years before the claim",
            "4 to 8 years": "Address changed 4 to 8 years before the claim",
            "no change": "No address change on record",
        }
    },
    "NumberOfCars": {
        "values": {
            "1 vehicle": "Policy covers 1 vehicle",
            "2 vehicles": "Policy covers 2 vehicles",
            "3 to 4": "Policy covers 3 to 4 vehicles",
            "5 to 8": "Policy covers 5 to 8 vehicles",
            "more than 8": "Policy covers more than 8 vehicles",
        }
    },
    "AgentType": {
        "values": {
            "External": "Policy sold through an external agent",
            "Internal": "Policy sold through an internal agent",
        }
    },
    "PoliceReportFiled": {"values": {"No": "No police report filed", "Yes": "Police report filed"}},
    "WitnessPresent": {"values": {"No": "No witness at the scene", "Yes": "Witness at the scene"}},
    "AccidentArea": {
        "values": {
            "Rural": "Accident happened in a rural area",
            "Urban": "Accident happened in an urban area",
        }
    },
    "Age": {
        "ranges": [
            {"max": 25, "text": "Policyholder is under 25"},
            {"min": 25, "max": 35, "text": "Policyholder is 25 to 34"},
            {"min": 35, "max": 50, "text": "Policyholder is 35 to 49"},
            {"min": 50, "max": 65, "text": "Policyholder is 50 to 64"},
            {"min": 65, "text": "Policyholder is 65 or older"},
        ],
        "missing": "Policyholder's age is not on file",
        "missing_values": [0],
    },
    "claim_gap_days": {
        "ranges": [
            {"max": 7, "text": "Claim filed within a week of the accident"},
            {"min": 7, "max": 14, "text": "Claim filed about a week after the accident"},
            {"min": 14, "max": 56, "text": "Claim filed {weeks} weeks after the accident"},
            {"min": 56, "text": "Claim filed {months} months after the accident"},
        ],
        "missing": "Accident or filing date not on record",
    },
    "NumberOfSuppliments": {
        "values": {
            "none": "No supplemental repair estimates",
            "1 to 2": "1 to 2 supplemental repair estimates",
            "3 to 5": "3 to 5 supplemental repair estimates",
            "more than 5": "More than 5 supplemental repair estimates",
        }
    },
}


# Coverage and vehicle category are tangled in this data ("Sport" is 93% liability-only), and
# "Vehicle is a sedan" on its own isn't a useful reason, so they are shown as one sentence.
REASON_GROUPS: list[dict[str, Any]] = [
    {
        "name": "coverage_and_vehicle",
        "features": ["BasePolicy", "VehicleCategory"],
        "phrases": {
            "BasePolicy": {
                "All Perils": "All-perils (comprehensive) policy",
                "Collision": "Collision policy",
                "Liability": "Liability-only policy",
            },
            "VehicleCategory": {
                "Sedan": "on a sedan",
                "Sport": "on a sports car",
                "Utility": "on a utility vehicle (SUV or truck)",
            },
        },
        "template": "{BasePolicy} {VehicleCategory}",
    }
]


def make_categories(train: pd.DataFrame, min_rows: int) -> list[str]:
    counts = train["Make"].value_counts()
    kept = sorted(str(m) for m, n in counts.items() if n >= min_rows)
    return [*kept, "Other"]


def feature_spec(name: str, *, make_categories: Sequence[str] | None = None) -> FeatureSpec:
    if name in FLAGS:
        return FeatureSpec(
            name=name,
            kind="flag",
            columns=(f"{name}__Yes",),
            positive="Yes",
            negative="No",
            rule=FLAGS[name]["rule"],
        )
    if name in BINARY:
        pos, neg = BINARY[name]
        return FeatureSpec(
            name=name,
            kind="binary",
            columns=(f"{name}__{column_slug(pos)}",),
            positive=pos,
            negative=neg,
        )
    if name in ORDINAL:
        return FeatureSpec(name=name, kind="ordinal", columns=(name,), order=tuple(ORDINAL[name]))
    if name in ONEHOT:
        cats = ONEHOT[name]
        return FeatureSpec(
            name=name,
            kind="onehot",
            columns=tuple(f"{name}__{column_slug(c)}" for c in cats),
            categories=tuple(cats),
        )
    if name == "Make":
        if make_categories is None:
            raise ValueError("Make needs make_categories from the training split")
        return FeatureSpec(
            name=name,
            kind="onehot",
            columns=tuple(f"Make__{column_slug(c)}" for c in make_categories),
            categories=tuple(make_categories),
            other="Other",
        )
    if name in NUMERIC:
        opts = NUMERIC[name]
        return FeatureSpec(
            name=name,
            kind="numeric",
            columns=(name,),
            allow_missing=bool(opts["allow_missing"]),
            missing_values=tuple(opts.get("missing_values", ())),
        )
    raise KeyError(f"No encoding defined for {name}")


def build_encoder(features: Iterable[str], train: pd.DataFrame, min_make_rows: int) -> Encoder:
    feats = list(features)
    forbidden = set(ALWAYS_EXCLUDED) | set(REDUNDANT)
    bad = [f for f in feats if f in forbidden]
    if bad:
        raise ValueError(f"Features that must never reach the model: {bad}")
    cats = make_categories(train, min_make_rows) if "Make" in feats else None
    return Encoder([feature_spec(f, make_categories=cats) for f in feats])


def reason_templates(encoder: Encoder) -> dict[str, Any]:
    features: dict[str, Any] = {}
    for f in encoder.features:
        if f.name in FLAGS:
            features[f.name] = {"values": {"Yes": FLAGS[f.name]["yes"], "No": FLAGS[f.name]["no"]}}
            continue
        if f.name not in REASONS:
            raise KeyError(f"Feature {f.name} has no plain-English sentence and cannot ship")
        t = dict(REASONS[f.name])
        if f.name == "Make":
            t["values"] = {
                c: "Vehicle make ({display}) has had more confirmed fraud than average"
                for c in f.categories
                if c != "Other"
            }
        features[f.name] = t
    names = {f.name for f in encoder.features}
    groups = [g for g in REASON_GROUPS if set(g["features"]) <= names]
    return {"features": features, "groups": groups, "display": {"Make": MAKE_DISPLAY}}


def to_records(df: pd.DataFrame, features: Iterable[str]) -> list[dict[str, Any]]:
    """Dataset-format feature dicts (what claim_features stores and the scorer receives)."""
    cols = list(features)
    sub = df[cols]
    records: list[dict[str, Any]] = []
    for row in sub.itertuples(index=False, name=None):
        rec: dict[str, Any] = {}
        for c, v in zip(cols, row, strict=True):
            if isinstance(v, float) and np.isnan(v):
                rec[c] = None
            elif isinstance(v, np.integer):
                rec[c] = int(v)
            elif isinstance(v, np.floating):
                rec[c] = float(v)
            else:
                rec[c] = v
        records.append(rec)
    return records
