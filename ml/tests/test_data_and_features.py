from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from model_runtime import ReasonTemplates

from ml.data import CATEGORIES, clean, data_issues, load_raw, validate_raw
from ml.features import (
    ALWAYS_EXCLUDED,
    CALENDAR,
    CANDIDATE_FEATURES,
    EXCLUDED_BY_DECISION,
    NO_SENTENCE,
    NOT_KNOWN_AT_FILING,
    PROTECTED,
    REASONS,
    REDUNDANT,
    build_encoder,
    reason_templates,
)
from ml.tests.synthetic import synthetic_dataset


def test_age_zero_becomes_missing_and_rows_without_claim_date_are_dropped(tmp_path: Path) -> None:
    df = synthetic_dataset(200, seed=3)
    df.loc[0, "MonthClaimed"] = "0"
    df.loc[0, "DayOfWeekClaimed"] = "0"
    df.loc[1, "Age"] = 0
    csv = tmp_path / "d.csv"
    df.to_csv(csv, index=False)
    raw = load_raw(csv)
    failures = validate_raw(raw)
    assert any(f["column"] == "MonthClaimed" for f in failures)
    issues = {i["id"]: i for i in data_issues(raw)}
    assert issues["no_claim_date"]["rows"] == 1
    cleaned = clean(raw)
    assert len(cleaned) == 199
    assert cleaned["Age"].isna().sum() == (raw["Age"] == 0).sum() - (
        1 if raw.loc[0, "Age"] == 0 else 0
    )
    assert not (cleaned["Age"] == 0).any()


def test_raw_validation_flags_unknown_categories() -> None:
    df = synthetic_dataset(50)
    df.loc[3, "Fault"] = "Nobody"
    failures = validate_raw(df.astype({c: str for c in CATEGORIES}))
    assert any(f["column"] == "Fault" and "Nobody" in f["values"] for f in failures)


def test_candidate_features_exclude_every_forbidden_column() -> None:
    forbidden = (
        set(ALWAYS_EXCLUDED)
        | set(CALENDAR)
        | set(PROTECTED)
        | set(REDUNDANT)
        | set(NOT_KNOWN_AT_FILING)
        | set(NO_SENTENCE)
        | set(EXCLUDED_BY_DECISION)
    )
    assert "Age" in EXCLUDED_BY_DECISION
    assert not forbidden & set(CANDIDATE_FEATURES)
    assert (
        "claim_gap_days" in CANDIDATE_FEATURES
    )  # the gap is kept even though calendar fields are not


@pytest.mark.parametrize("bad", [*ALWAYS_EXCLUDED, *REDUNDANT])
def test_encoder_refuses_leaky_or_redundant_columns(bad: str) -> None:
    train = synthetic_dataset(100)
    with pytest.raises(ValueError):
        build_encoder(["Fault", bad], train, min_make_rows=5)


def test_every_candidate_feature_has_a_sentence_for_every_value() -> None:
    train = synthetic_dataset(500)
    enc = build_encoder(CANDIDATE_FEATURES, train, min_make_rows=5)
    templates = ReasonTemplates(reason_templates(enc))
    for f in enc.features:
        assert templates.has(f.name)
        if f.kind in ("binary",):
            values = [f.positive, f.negative]
        elif f.kind == "ordinal":
            values = list(f.order)
        elif f.kind == "onehot":
            values = list(CATEGORIES.get(f.name, f.categories))
        elif f.name == "Age":
            values = [None, 0, 18, 30, 45, 60, 80]
        elif f.name == "Deductible":
            values = [300, 400, 500, 700]
        else:  # claim_gap_days
            values = [0, 3, 7, 10, 14, 30, 55, 56, 120, 361]
        for v in values:
            s = templates.sentence(f.name, v)
            assert s and "{" not in s, (f.name, v, s)
            for jargon in ("SHAP", "probability", "log-odds", "feature", "score"):
                assert jargon.lower() not in s.lower(), (f.name, v, s)


def test_gap_sentences_read_naturally() -> None:
    templates = ReasonTemplates({"features": {"claim_gap_days": REASONS["claim_gap_days"]}})
    assert templates.sentence("claim_gap_days", 2) == "Claim filed within a week of the accident"
    assert templates.sentence("claim_gap_days", 42) == "Claim filed 6 weeks after the accident"
    assert templates.sentence("claim_gap_days", 120) == "Claim filed 4 months after the accident"


def test_feature_without_sentence_cannot_ship() -> None:
    train = synthetic_dataset(100)
    enc = build_encoder(["Fault", "WeekOfMonth"], train, min_make_rows=5)
    with pytest.raises(KeyError):
        reason_templates(enc)


def test_make_groups_rare_values_as_other() -> None:
    train = pd.DataFrame({"Make": ["Honda"] * 30 + ["Ferrari"] * 2})
    enc = build_encoder(["Make"], train, min_make_rows=10)
    x = enc.transform([{"Make": "Ferrari"}, {"Make": "Honda"}, {"Make": "Lexus"}])
    other = enc.columns.index("Make__Other")
    assert x[0, other] == 1 and x[2, other] == 1 and x[1, other] == 0
    assert np.allclose(x.sum(axis=1), 1)


def test_coverage_and_vehicle_are_shown_as_one_sentence() -> None:
    train = synthetic_dataset(300)
    enc = build_encoder(CANDIDATE_FEATURES, train, min_make_rows=5)
    templates = ReasonTemplates(reason_templates(enc))
    [group] = templates.groups
    assert set(group.features) == {"BasePolicy", "VehicleCategory"}
    for base in CATEGORIES["BasePolicy"]:
        for vehicle in CATEGORIES["VehicleCategory"]:
            s = group.sentence({"BasePolicy": base, "VehicleCategory": vehicle})
            assert s[0].isupper() and " on a " in s
    assert (
        group.sentence({"BasePolicy": "All Perils", "VehicleCategory": "Sedan"})
        == "All-perils (comprehensive) policy on a sedan"
    )
