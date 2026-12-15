"""Load ONLY the test-period claims, and split the label off immediately.

Rows handed to the synthetic-field and description code never contain the label: the label goes
into a separate dict that only the ground-truth writer receives. Train and validation rows never
leave this module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.config import LABEL
from ml.data import clean, file_sha256, load_raw
from ml.dates import add_dates
from ml.split import time_split

FORBIDDEN_KEYS = (LABEL, "fraud", "fraud_found", "is_fraud", "ground_truth")


class LabelLeakError(AssertionError):
    pass


def assert_no_label(row: dict[str, Any]) -> None:
    """Guard for every function that builds display fields or prompts."""
    leaked = [k for k in row if k in FORBIDDEN_KEYS]
    if leaked:
        raise LabelLeakError(f"label field(s) {leaked} reached code that must never see them")


@dataclass(frozen=True)
class PeriodData:
    rows: list[dict[str, Any]]  # test-period claims in filed-date order, WITHOUT the label
    labels: dict[int, bool]  # dataset row id (PolicyNumber) -> fraud: only for truth.ground_truth
    data_sha256: str
    split_report: dict[str, Any]


def _clean_value(v: Any) -> Any:
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, pd.Timestamp):
        return v.date()
    return v


def load_test_period(data_path: Path, bundle_dir: Path) -> PeriodData:
    if not data_path.exists():
        raise SystemExit(
            f"The source data isn't there: {data_path}. Download fraud_oracle.csv from Kaggle "
            "(Vehicle Insurance Claim Fraud Detection) into data/, then run `make reseed`."
        )
    raw = load_raw(data_path)
    df = add_dates(clean(raw))
    split = time_split(df)
    test = df.iloc[split.test].sort_values(["filed_date", "PolicyNumber"]).reset_index(drop=True)

    expected = json.loads((bundle_dir / "split_report.json").read_text())["splits"]["test"]
    if len(test) != expected["rows"] or int(test[LABEL].sum()) != expected["fraud"]:
        raise RuntimeError(
            f"Test period doesn't match the model's split report: {len(test)} rows / "
            f"{int(test[LABEL].sum())} fraud vs {expected['rows']} / {expected['fraud']}"
        )
    labels = {int(pid): bool(y) for pid, y in zip(test["PolicyNumber"], test[LABEL], strict=True)}
    rows = []
    for rec in test.drop(columns=[LABEL]).to_dict("records"):
        row = {str(k): _clean_value(v) for k, v in rec.items()}
        assert_no_label(row)
        rows.append(row)
    return PeriodData(
        rows=rows, labels=labels, data_sha256=file_sha256(data_path), split_report=expected
    )
