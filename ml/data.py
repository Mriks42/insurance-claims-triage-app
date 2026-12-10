"""Load and validate the Kaggle dataset, and report data issues.

``validate_raw`` checks the CSV as delivered (collecting every failure), ``clean``
applies the documented fixes, and ``CLEAN_SCHEMA`` must pass on the cleaned frame.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandera.pandas as pa

from ml.config import LABEL

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

CATEGORIES: dict[str, list[str]] = {
    "Month": MONTHS,
    "DayOfWeek": WEEKDAYS,
    "Make": [
        "Accura",
        "BMW",
        "Chevrolet",
        "Dodge",
        "Ferrari",
        "Ford",
        "Honda",
        "Jaguar",
        "Lexus",
        "Mazda",
        "Mecedes",
        "Mercury",
        "Nisson",
        "Pontiac",
        "Porche",
        "Saab",
        "Saturn",
        "Toyota",
        "VW",
    ],
    "AccidentArea": ["Rural", "Urban"],
    "DayOfWeekClaimed": WEEKDAYS,
    "MonthClaimed": MONTHS,
    "Sex": ["Female", "Male"],
    "MaritalStatus": ["Divorced", "Married", "Single", "Widow"],
    "Fault": ["Policy Holder", "Third Party"],
    "PolicyType": [
        "Sedan - All Perils",
        "Sedan - Collision",
        "Sedan - Liability",
        "Sport - All Perils",
        "Sport - Collision",
        "Sport - Liability",
        "Utility - All Perils",
        "Utility - Collision",
        "Utility - Liability",
    ],
    "VehicleCategory": ["Sedan", "Sport", "Utility"],
    "VehiclePrice": [
        "less than 20000",
        "20000 to 29000",
        "30000 to 39000",
        "40000 to 59000",
        "60000 to 69000",
        "more than 69000",
    ],
    "Days_Policy_Accident": ["none", "1 to 7", "8 to 15", "15 to 30", "more than 30"],
    "Days_Policy_Claim": ["none", "1 to 7", "8 to 15", "15 to 30", "more than 30"],
    "PastNumberOfClaims": ["none", "1", "2 to 4", "more than 4"],
    "AgeOfVehicle": [
        "new",
        "2 years",
        "3 years",
        "4 years",
        "5 years",
        "6 years",
        "7 years",
        "more than 7",
    ],
    "AgeOfPolicyHolder": [
        "16 to 17",
        "18 to 20",
        "21 to 25",
        "26 to 30",
        "31 to 35",
        "36 to 40",
        "41 to 50",
        "51 to 65",
        "over 65",
    ],
    "PoliceReportFiled": ["No", "Yes"],
    "WitnessPresent": ["No", "Yes"],
    "AgentType": ["External", "Internal"],
    "NumberOfSuppliments": ["none", "1 to 2", "3 to 5", "more than 5"],
    "AddressChange_Claim": [
        "under 6 months",
        "1 year",
        "2 to 3 years",
        "4 to 8 years",
        "no change",
    ],
    "NumberOfCars": ["1 vehicle", "2 vehicles", "3 to 4", "5 to 8", "more than 8"],
    "BasePolicy": ["All Perils", "Collision", "Liability"],
}

EXPECTED_COLUMNS = [
    "Month",
    "WeekOfMonth",
    "DayOfWeek",
    "Make",
    "AccidentArea",
    "DayOfWeekClaimed",
    "MonthClaimed",
    "WeekOfMonthClaimed",
    "Sex",
    "MaritalStatus",
    "Age",
    "Fault",
    "PolicyType",
    "VehicleCategory",
    "VehiclePrice",
    "FraudFound_P",
    "PolicyNumber",
    "RepNumber",
    "Deductible",
    "DriverRating",
    "Days_Policy_Accident",
    "Days_Policy_Claim",
    "PastNumberOfClaims",
    "AgeOfVehicle",
    "AgeOfPolicyHolder",
    "PoliceReportFiled",
    "WitnessPresent",
    "AgentType",
    "NumberOfSuppliments",
    "AddressChange_Claim",
    "NumberOfCars",
    "Year",
    "BasePolicy",
]


def _cat(name: str, allow: list[str] | None = None) -> pa.Column:
    return pa.Column(None, pa.Check.isin(allow or CATEGORIES[name]), nullable=False, name=name)


def _schema(*, raw: bool) -> pa.DataFrameSchema:
    cols: dict[str, pa.Column] = {name: _cat(name) for name in CATEGORIES}
    cols.update(
        WeekOfMonth=pa.Column(int, pa.Check.in_range(1, 5)),
        WeekOfMonthClaimed=pa.Column(int, pa.Check.in_range(1, 5)),
        Year=pa.Column(int, pa.Check.isin([1994, 1995, 1996])),
        FraudFound_P=pa.Column(int, pa.Check.isin([0, 1])),
        PolicyNumber=pa.Column(int, unique=True),
        RepNumber=pa.Column(int, pa.Check.in_range(1, 16)),
        Deductible=pa.Column(int, pa.Check.isin([300, 400, 500, 700])),
        DriverRating=pa.Column(int, pa.Check.isin([1, 2, 3, 4])),
    )
    if raw:
        # As delivered: Age 0 means "not recorded"; recorded ages are 16–80.
        cols["Age"] = pa.Column(int, pa.Check(lambda s: (s == 0) | s.between(16, 100)))
    else:
        cols["Age"] = pa.Column(float, pa.Check.in_range(16, 100), nullable=True)
        cols["AgeOfPolicyHolder"] = pa.Column(
            None, pa.Check.isin(CATEGORIES["AgeOfPolicyHolder"][1:]), nullable=True
        )
    return pa.DataFrameSchema(cols, strict=True, coerce=False, ordered=False)


RAW_SCHEMA = _schema(raw=True)
CLEAN_SCHEMA = _schema(raw=False)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Kaggle 'Vehicle Insurance Fraud Detection' dataset "
            "(fraud_oracle.csv) into data/."
        )
    df = pd.read_csv(path)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    for name in CATEGORIES:
        df[name] = df[name].astype(str)
    return df


def validate_raw(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Validate as delivered; return schema failures grouped by column and check."""
    try:
        RAW_SCHEMA.validate(df, lazy=True)
        return []
    except pa.errors.SchemaErrors as err:
        fc = err.failure_cases
        out = []
        for (column, check), grp in fc.groupby(["column", "check"], dropna=False):
            out.append(
                {
                    "column": str(column),
                    "check": str(check),
                    "rows": len(grp),
                    "values": sorted({str(v) for v in grp["failure_case"]})[:10],
                }
            )
        return out


def data_issues(raw: pd.DataFrame) -> list[dict[str, Any]]:
    """Semantic issues found in M0, recomputed from the data on every run."""
    issues: list[dict[str, Any]] = []
    age0 = raw["Age"] == 0
    band_1617 = raw["AgeOfPolicyHolder"] == "16 to 17"
    same_rows = bool((age0 == band_1617).all())
    issues.append(
        {
            "id": "age_zero",
            "title": "Age = 0 means 'not recorded'",
            "rows": int(age0.sum()),
            "detail": (
                (
                    f"All {int(age0.sum())} rows with Age = 0, and only those, are in the '16 to 17' "
                    "band, so that band was derived from the 0 and is also 'not recorded'."
                    if same_rows
                    else f"{int(age0.sum())} rows have Age = 0; {int((age0 & band_1617).sum())} of "
                    f"the {int(band_1617.sum())} '16 to 17' rows are among them."
                )
                + f" Fraud rate in these rows: {raw.loc[age0, LABEL].mean():.1%}."
            ),
            "action": "Age set to missing; AgeOfPolicyHolder '16 to 17' set to missing.",
        }
    )
    no_claim_date = (raw["MonthClaimed"] == "0") | (raw["DayOfWeekClaimed"] == "0")
    issues.append(
        {
            "id": "no_claim_date",
            "title": "Claim date missing",
            "rows": int(no_claim_date.sum()),
            "detail": "MonthClaimed and DayOfWeekClaimed are '0'; the claim cannot be placed in time. "
            f"PolicyNumber(s): {raw.loc[no_claim_date, 'PolicyNumber'].tolist()}.",
            "action": "Row dropped before the split.",
        }
    )
    vehicle_part = raw["PolicyType"].str.split(" - ").str[0]
    conflict = vehicle_part != raw["VehicleCategory"]
    issues.append(
        {
            "id": "policytype_conflict",
            "title": "PolicyType and VehicleCategory disagree",
            "rows": int(conflict.sum()),
            "detail": (
                "PolicyType is VehicleCategory × BasePolicy, but "
                f"{int(conflict.sum())} rows disagree on the vehicle (all 'Sedan - Liability' rows "
                "are VehicleCategory 'Sport'). "
                f"{(raw.loc[raw['VehicleCategory'] == 'Sport', 'BasePolicy'] == 'Liability').mean():.0%}"
                " of 'Sport' rows are liability-only."
            ),
            "action": "PolicyType dropped as redundant; VehicleCategory + BasePolicy used.",
        }
    )
    typos = {"Accura": "Acura", "Mecedes": "Mercedes-Benz", "Nisson": "Nissan", "Porche": "Porsche"}
    counts = raw["Make"].value_counts()
    issues.append(
        {
            "id": "make_typos",
            "title": "Misspelled and rare vehicle makes",
            "rows": int(raw["Make"].isin(list(typos)).sum()),
            "detail": "Typos: "
            + ", ".join(f"{k} → {v}" for k, v in typos.items())
            + ". Rare makes: "
            + ", ".join(f"{k} ({v})" for k, v in counts[counts < 50].items())
            + ".",
            "action": "Display names corrected; makes rarer than the threshold grouped as 'Other'.",
        }
    )
    skew = {
        "PoliceReportFiled = No": (raw["PoliceReportFiled"] == "No").mean(),
        "WitnessPresent = No": (raw["WitnessPresent"] == "No").mean(),
        "AgentType = External": (raw["AgentType"] == "External").mean(),
        "Deductible = 400": (raw["Deductible"] == 400).mean(),
        "Days_Policy_Accident = more than 30": (
            raw["Days_Policy_Accident"] == "more than 30"
        ).mean(),
    }
    issues.append(
        {
            "id": "low_variation",
            "title": "Fields that barely vary",
            "rows": None,
            "detail": "; ".join(f"{k}: {v:.1%}" for k, v in skew.items()),
            "action": "Kept; their reasons only appear for the rare values.",
        }
    )
    return issues


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    keep = (df["MonthClaimed"] != "0") & (df["DayOfWeekClaimed"] != "0")
    df = df.loc[keep].copy()
    df["Age"] = df["Age"].astype(float).where(df["Age"] != 0, np.nan)
    df["AgeOfPolicyHolder"] = df["AgeOfPolicyHolder"].where(
        df["AgeOfPolicyHolder"] != "16 to 17", None
    )
    CLEAN_SCHEMA.validate(df, lazy=False)
    return df.reset_index(drop=True)
