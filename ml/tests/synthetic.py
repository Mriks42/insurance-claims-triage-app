"""A small synthetic dataset with the Kaggle schema, for tests and CI (the real CSV isn't committed).

Values follow the real categories; the label depends on a few features so models have
something to learn. Nothing here resembles real claims.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ml.data import CATEGORIES, EXPECTED_COLUMNS, MONTHS, WEEKDAYS


def synthetic_dataset(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    def pick(name: str, p: list[float] | None = None) -> np.ndarray:
        return rng.choice(CATEGORIES[name], size=n, p=p)

    month_idx = rng.integers(0, 12, n)
    lag = rng.choice([0, 0, 0, 1, 1, 2, 5], size=n)
    claim_month_idx = (month_idx + lag) % 12
    vehicle = pick("VehicleCategory", [0.6, 0.35, 0.05])
    base = pick("BasePolicy", [0.3, 0.35, 0.35])
    age = rng.integers(18, 80, n)
    age[rng.random(n) < 0.03] = 0
    df = pd.DataFrame(
        {
            "Month": [MONTHS[i] for i in month_idx],
            "WeekOfMonth": rng.integers(1, 6, n),
            "DayOfWeek": rng.choice(WEEKDAYS, n),
            "Make": pick("Make"),
            "AccidentArea": pick("AccidentArea", [0.15, 0.85]),
            "DayOfWeekClaimed": rng.choice(WEEKDAYS, n),
            "MonthClaimed": [MONTHS[i] for i in claim_month_idx],
            "WeekOfMonthClaimed": rng.integers(1, 6, n),
            "Sex": pick("Sex", [0.2, 0.8]),
            "MaritalStatus": pick("MaritalStatus", [0.05, 0.6, 0.3, 0.05]),
            "Age": age,
            "Fault": pick("Fault", [0.7, 0.3]),
            "PolicyType": [f"{v} - {b}" for v, b in zip(vehicle, base, strict=True)],
            "VehicleCategory": vehicle,
            "VehiclePrice": pick("VehiclePrice"),
            "PolicyNumber": np.arange(1, n + 1),
            "RepNumber": rng.integers(1, 17, n),
            "Deductible": rng.choice([300, 400, 500, 700], n, p=[0.05, 0.85, 0.05, 0.05]),
            "DriverRating": rng.integers(1, 5, n),
            "Days_Policy_Accident": pick("Days_Policy_Accident", [0.02, 0.02, 0.02, 0.04, 0.9]),
            "Days_Policy_Claim": pick("Days_Policy_Claim", [0.02, 0.02, 0.02, 0.04, 0.9]),
            "PastNumberOfClaims": pick("PastNumberOfClaims"),
            "AgeOfVehicle": pick("AgeOfVehicle"),
            "AgeOfPolicyHolder": np.where(age == 0, "16 to 17", "31 to 35"),
            "PoliceReportFiled": pick("PoliceReportFiled", [0.9, 0.1]),
            "WitnessPresent": pick("WitnessPresent", [0.95, 0.05]),
            "AgentType": pick("AgentType", [0.95, 0.05]),
            "NumberOfSuppliments": pick("NumberOfSuppliments"),
            "AddressChange_Claim": pick("AddressChange_Claim", [0.02, 0.03, 0.05, 0.05, 0.85]),
            "NumberOfCars": pick("NumberOfCars", [0.9, 0.05, 0.03, 0.01, 0.01]),
            "Year": rng.choice([1994, 1995, 1996], n, p=[0.4, 0.35, 0.25]),
            "BasePolicy": base,
        }
    )
    logit = (
        -3.4
        + 1.6 * (df["Fault"] == "Policy Holder")
        + 0.9 * (df["BasePolicy"] == "All Perils")
        - 1.5 * (df["BasePolicy"] == "Liability")
        + 0.6 * (df["AccidentArea"] == "Rural")
        + 0.8 * (df["Age"] == 0)
        + 0.03 * lag
    )
    df["FraudFound_P"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df[EXPECTED_COLUMNS]


def write_synthetic_csv(path: Path, n: int = 3000, seed: int = 0) -> Path:
    synthetic_dataset(n, seed).to_csv(path, index=False)
    return path
