"""Rebuild accident and filed dates from the dataset's calendar fields.

The dataset gives year, month, week-of-month and weekday for the accident, and
month, week-of-month and weekday for the claim. No single week-of-month convention
maps every row to a real date, so each date resolves to the date in that month with
the stated weekday that is closest to the middle of the stated week (day 7·(w−1)+4,
capped at month end). That always yields a valid date. A claim month earlier than
the accident month means the claim was filed the following year.
"""

from __future__ import annotations

import calendar
import datetime as dt

import pandas as pd

from ml.data import MONTHS, WEEKDAYS

MONTH_NUM = {m: i + 1 for i, m in enumerate(MONTHS)}
WEEKDAY_NUM = {d: i for i, d in enumerate(WEEKDAYS)}


def resolve_date(year: int, month: int, week: int, weekday: int) -> dt.date:
    """Date in (year, month) with the given weekday closest to the middle of week ``week``."""
    if not 1 <= month <= 12:
        raise ValueError(f"month out of range: {month}")
    if not 1 <= week <= 5:
        raise ValueError(f"week out of range: {week}")
    if not 0 <= weekday <= 6:
        raise ValueError(f"weekday out of range: {weekday}")
    days_in_month = calendar.monthrange(year, month)[1]
    anchor = min(7 * (week - 1) + 4, days_in_month)
    candidates = [
        d for d in range(1, days_in_month + 1) if dt.date(year, month, d).weekday() == weekday
    ]
    best = min(candidates, key=lambda d: (abs(d - anchor), d))
    return dt.date(year, month, best)


def claim_year(accident_year: int, accident_month: int, claim_month: int) -> int:
    return accident_year + (1 if claim_month < accident_month else 0)


def add_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with accident_date, filed_date, raw_gap_days and claim_gap_days (≥ 0)."""
    out = df.copy()
    acc_month = out["Month"].map(MONTH_NUM)
    clm_month = out["MonthClaimed"].map(MONTH_NUM)
    if acc_month.isna().any() or clm_month.isna().any():
        raise ValueError("Unknown month value; run ml.data.clean first")
    accident = [
        resolve_date(int(y), int(m), int(w), WEEKDAY_NUM[d])
        for y, m, w, d in zip(
            out["Year"], acc_month, out["WeekOfMonth"], out["DayOfWeek"], strict=True
        )
    ]
    filed = [
        resolve_date(claim_year(int(y), int(am), int(cm)), int(cm), int(w), WEEKDAY_NUM[d])
        for y, am, cm, w, d in zip(
            out["Year"],
            acc_month,
            clm_month,
            out["WeekOfMonthClaimed"],
            out["DayOfWeekClaimed"],
            strict=True,
        )
    ]
    out["accident_date"] = pd.to_datetime(accident)
    out["filed_date"] = pd.to_datetime(filed)
    out["raw_gap_days"] = (out["filed_date"] - out["accident_date"]).dt.days.astype(int)
    out["claim_gap_days"] = out["raw_gap_days"].clip(lower=0).astype(int)
    return out


def gap_summary(df: pd.DataFrame) -> dict[str, object]:
    neg = df["raw_gap_days"] < 0
    same_week = (
        neg & (df["WeekOfMonth"] == df["WeekOfMonthClaimed"]) & (df["Month"] == df["MonthClaimed"])
    )
    month_gap = (df["MonthClaimed"].map(MONTH_NUM) - df["Month"].map(MONTH_NUM)) % 12
    q = df["claim_gap_days"].quantile([0.5, 0.9, 0.99])
    return {
        "negative_gaps_clipped": int(neg.sum()),
        "negative_gaps_same_week": int(same_week.sum()),
        "filed_following_year": int(
            (df["MonthClaimed"].map(MONTH_NUM) < df["Month"].map(MONTH_NUM)).sum()
        ),
        "share_same_month": float((month_gap == 0).mean()),
        "share_next_month": float((month_gap == 1).mean()),
        "gap_median_days": float(q.loc[0.5]),
        "gap_p90_days": float(q.loc[0.9]),
        "gap_p99_days": float(q.loc[0.99]),
        "gap_max_days": int(df["claim_gap_days"].max()),
    }
