from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from ml.config import LABEL
from ml.dates import add_dates, claim_year, resolve_date
from ml.split import split_report, time_split


@pytest.mark.parametrize("year", [1994, 1995, 1996, 1997])
def test_resolve_date_is_always_valid_and_keeps_weekday(year: int) -> None:
    for month in range(1, 13):
        for week in range(1, 6):
            for weekday in range(7):
                d = resolve_date(year, month, week, weekday)
                assert d.year == year and d.month == month
                assert d.weekday() == weekday


def test_week_five_stays_in_month_and_week_one_near_start() -> None:
    d5 = resolve_date(1995, 2, 5, 1)  # February 1995, week 5, Tuesday
    assert d5.month == 2 and d5.day >= 22
    d1 = resolve_date(1995, 2, 1, 1)
    assert d1.day <= 7


def test_december_accident_january_claim_rolls_into_next_year() -> None:
    assert claim_year(1995, 12, 1) == 1996
    assert claim_year(1995, 3, 3) == 1995
    df = pd.DataFrame(
        {
            "Year": [1995],
            "Month": ["Dec"],
            "WeekOfMonth": [4],
            "DayOfWeek": ["Friday"],
            "MonthClaimed": ["Jan"],
            "WeekOfMonthClaimed": [1],
            "DayOfWeekClaimed": ["Monday"],
        }
    )
    out = add_dates(df)
    assert out.loc[0, "filed_date"].year == 1996
    assert 0 < out.loc[0, "claim_gap_days"] < 40


def test_claim_before_accident_in_same_week_is_clipped_to_zero() -> None:
    df = pd.DataFrame(
        {
            "Year": [1995],
            "Month": ["Mar"],
            "WeekOfMonth": [2],
            "DayOfWeek": ["Monday"],  # resolves to 13 March 1995
            "MonthClaimed": ["Mar"],
            "WeekOfMonthClaimed": [2],
            "DayOfWeekClaimed": ["Friday"],  # resolves to 10 March 1995
        }
    )
    out = add_dates(df)
    assert out.loc[0, "raw_gap_days"] < 0
    assert out.loc[0, "claim_gap_days"] == 0


def test_split_has_no_time_overlap_and_training_is_strictly_earlier(dated: pd.DataFrame) -> None:
    split = time_split(dated)
    dates = {k: set(dated.iloc[split.indices(k)]["filed_date"]) for k in ("train", "val", "test")}
    assert not dates["train"] & dates["val"]
    assert not dates["val"] & dates["test"]
    assert not dates["train"] & dates["test"]
    assert max(dates["train"]) < min(dates["val"])
    assert max(dates["val"]) < min(dates["test"])
    assert max(dates["train"]) < min(dates["test"])


def test_split_covers_every_row_once_and_report_reconciles(dated: pd.DataFrame) -> None:
    split = time_split(dated)
    all_idx = np.concatenate([split.train, split.val, split.test])
    assert len(all_idx) == len(dated) == len(set(all_idx.tolist()))
    rep = split_report(dated, split)
    assert sum(s["rows"] for s in rep["splits"].values()) == len(dated)
    assert sum(s["fraud"] for s in rep["splits"].values()) == int(dated[LABEL].sum())
    shares = [rep["splits"][k]["share"] for k in ("train", "val", "test")]
    assert shares[0] == pytest.approx(0.70, abs=0.03)
    assert shares[1] == pytest.approx(0.15, abs=0.03)


def test_split_is_deterministic(dated: pd.DataFrame) -> None:
    a, b = time_split(dated), time_split(dated.copy())
    for k in ("train", "val", "test"):
        assert np.array_equal(a.indices(k), b.indices(k))


def test_resolve_date_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        resolve_date(1995, 13, 1, 0)
    with pytest.raises(ValueError):
        resolve_date(1995, 1, 6, 0)
    assert isinstance(resolve_date(1996, 2, 5, 3), dt.date)
