"""Time-based split by filed date, with cuts on date boundaries (no date in two splits)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ml.config import LABEL

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class TimeSplit:
    train: np.ndarray  # row positions into the frame given to time_split
    val: np.ndarray
    test: np.ndarray
    train_end: pd.Timestamp
    val_end: pd.Timestamp

    def indices(self, name: str) -> np.ndarray:
        return {"train": self.train, "val": self.val, "test": self.test}[name]


def time_split(df: pd.DataFrame, fractions: tuple[float, float] = (0.70, 0.85)) -> TimeSplit:
    """Train gets the earliest ~70% of claims by filed date, validation the next ~15%, test the rest.

    Each cut is the first filed date at which the cumulative share reaches the fraction;
    every claim filed on or before that date goes to the earlier split.
    """
    if "filed_date" not in df.columns:
        raise ValueError("filed_date missing; run ml.dates.add_dates first")
    per_day = df.groupby("filed_date").size().sort_index()
    cum = per_day.cumsum() / len(df)
    train_end = pd.Timestamp(cum.index[int(np.argmax(cum.to_numpy() >= fractions[0]))])
    val_end = pd.Timestamp(cum.index[int(np.argmax(cum.to_numpy() >= fractions[1]))])
    filed = df["filed_date"].to_numpy()
    positions = np.arange(len(df))
    train = positions[filed <= np.datetime64(train_end)]
    val = positions[(filed > np.datetime64(train_end)) & (filed <= np.datetime64(val_end))]
    test = positions[filed > np.datetime64(val_end)]
    return TimeSplit(train=train, val=val, test=test, train_end=train_end, val_end=val_end)


def split_report(df: pd.DataFrame, split: TimeSplit) -> dict[str, Any]:
    total = len(df)
    report: dict[str, Any] = {"total_rows": total, "basis": "filed_date", "splits": {}}
    for name in SPLITS:
        part = df.iloc[split.indices(name)]
        report["splits"][name] = {
            "start": part["filed_date"].min().date().isoformat(),
            "end": part["filed_date"].max().date().isoformat(),
            "rows": len(part),
            "share": round(len(part) / total, 4),
            "fraud": int(part[LABEL].sum()),
            "fraud_rate": round(float(part[LABEL].mean()), 4),
        }
    return report


def label_drift(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Fraud rate by filing quarter (shows the label's instability over time)."""
    q = df["filed_date"].dt.to_period("Q")
    out = []
    for period, grp in df.groupby(q):
        out.append(
            {
                "quarter": str(period),
                "rows": len(grp),
                "fraud": int(grp[LABEL].sum()),
                "fraud_rate": round(float(grp[LABEL].mean()), 4),
            }
        )
    return out


def rolling_folds(
    dev: pd.DataFrame, n_chunks: int = 8, n_folds: int = 4
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds inside the development period (train + validation).

    The period is cut into ``n_chunks`` equal-sized, date-aligned chunks. Fold k trains on
    every chunk before chunk k and validates on chunk k, for the last ``n_folds`` chunks, so
    each fold's training data is strictly earlier than its validation data.
    """
    per_day = dev.groupby("filed_date").size().sort_index()
    cum = (per_day.cumsum() / len(dev)).to_numpy()
    days = per_day.index.to_numpy()
    cuts = [days[int(np.argmax(cum >= k / n_chunks))] for k in range(1, n_chunks)]
    filed = dev["filed_date"].to_numpy()
    chunk = np.searchsorted(np.asarray(cuts), filed, side="left")
    positions = np.arange(len(dev))
    return [
        (positions[chunk < k], positions[chunk == k]) for k in range(n_chunks - n_folds, n_chunks)
    ]


def fold_report(
    dev: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]]
) -> list[dict[str, Any]]:
    out = []
    for i, (tr, va) in enumerate(folds, start=1):
        t, v = dev.iloc[tr], dev.iloc[va]
        out.append(
            {
                "fold": i,
                "train_start": t["filed_date"].min().date().isoformat(),
                "train_end": t["filed_date"].max().date().isoformat(),
                "train_rows": len(t),
                "train_fraud": int(t[LABEL].sum()),
                "val_start": v["filed_date"].min().date().isoformat(),
                "val_end": v["filed_date"].max().date().isoformat(),
                "val_rows": len(v),
                "val_fraud": int(v[LABEL].sum()),
            }
        )
    return out
