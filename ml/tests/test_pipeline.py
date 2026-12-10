"""End-to-end pipeline on synthetic data: excluded features, determinism, bundle round trip."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from model_runtime import TIERS, BundleError, load_bundle

from ml.config import LABEL
from ml.features import ALWAYS_EXCLUDED, CALENDAR, PROTECTED, REDUNDANT, build_encoder, to_records
from ml.modeling import fit
from ml.split import time_split
from ml.tests.conftest import tiny_config

FORBIDDEN = set(ALWAYS_EXCLUDED) | set(CALENDAR) | set(PROTECTED) | set(REDUNDANT)


def _column_owners(bundle: Path) -> set[str]:
    pre = json.loads((bundle / "preprocessing.json").read_text())
    return {f["name"] for f in pre["features"]}


def test_excluded_features_never_reach_the_model(trained: dict[str, Any]) -> None:
    bundle = trained["bundle"]
    metrics = trained["metrics"]
    owners = _column_owners(bundle)
    assert not owners & FORBIDDEN
    # check the fitted model object, not only the config
    inputs = metrics["model"]["model_inputs"]
    assert inputs == metrics["model"]["encoded_columns"]
    for col in inputs:
        assert col.split("__")[0] in owners
        assert col.split("__")[0] not in FORBIDDEN
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert not set(manifest["features"]) & FORBIDDEN


def test_bundle_loads_and_scores_like_training(
    trained: dict[str, Any], dated: pd.DataFrame
) -> None:
    model = load_bundle(trained["bundle"])
    features = trained["metrics"]["model"]["features"]
    split = time_split(dated)
    test = dated.iloc[split.test]
    records = to_records(test, features)
    results = model.score(records)
    assert len(results) == len(test)
    for r in results:
        assert r.tier in TIERS
        assert 0 <= r.percentile <= 99
        assert 0.0 <= r.risk_score <= 1.0
        assert len(r.reasons) <= 3
        assert all(reason.contribution > 0 for reason in r.reasons)
        assert all(reason.sentence for reason in r.reasons)
        assert len(r.feature_vector) == len(model.encoder.columns)
    # tier shares on the test period are in the right ballpark of 5 / 15 / 80
    high = np.mean([r.tier == "high" for r in results])
    assert high < 0.25


def test_bundle_rejects_tampered_files(trained: dict[str, Any], tmp_path: Path) -> None:
    copy = tmp_path / "bundle"
    shutil.copytree(trained["bundle"], copy)
    thresholds = json.loads((copy / "thresholds.json").read_text())
    thresholds["high"] = -99
    (copy / "thresholds.json").write_text(json.dumps(thresholds))
    with pytest.raises(BundleError):
        load_bundle(copy)


def test_bundle_contains_everything_the_card_needs(trained: dict[str, Any]) -> None:
    bundle = trained["bundle"]
    for name in (
        "manifest.json",
        "preprocessing.json",
        "calibration.json",
        "thresholds.json",
        "percentiles.json",
        "reasons.json",
        "metrics.json",
        "fairness.json",
        "split_report.json",
        "data_issues.json",
    ):
        assert (bundle / name).exists(), name
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert len(manifest["data_sha256"]) == 64
    assert manifest["git_commit"]
    percentiles = json.loads((bundle / "percentiles.json").read_text())
    ref = percentiles["reference_margins"]
    assert ref == sorted(ref)


@pytest.mark.parametrize("family", ["xgboost", "lightgbm", "logistic"])
def test_model_fitting_is_deterministic(dated: pd.DataFrame, family: str) -> None:
    split = time_split(dated)
    train = dated.iloc[split.train]
    val = dated.iloc[split.val]
    feats = ["Fault", "BasePolicy", "VehicleCategory", "Age", "claim_gap_days", "Make"]
    enc = build_encoder(feats, train, min_make_rows=20)
    xtr, xva = enc.transform(to_records(train, feats)), enc.transform(to_records(val, feats))
    ytr = train[LABEL].to_numpy()
    params = {
        "xgboost": {
            "num_boost_round": 60,
            "eta": 0.1,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        "lightgbm": {
            "num_boost_round": 60,
            "learning_rate": 0.1,
            "num_leaves": 15,
            "bagging_fraction": 0.8,
            "feature_fraction": 0.8,
        },
        "logistic": {"alpha": 1.0},
    }[family]
    a = fit(family, xtr, ytr, params, 42, enc).margin(xva)
    b = fit(family, xtr, ytr, params, 42, enc).margin(xva)
    assert np.array_equal(a, b)


def test_full_pipeline_is_deterministic(
    trained: dict[str, Any], synthetic_csv: Path, tmp_path: Path
) -> None:
    from ml.train import run

    again = run(tiny_config(tmp_path, synthetic_csv))
    first = trained["metrics"]
    assert again["model"]["family"] == first["model"]["family"]
    assert again["model"]["params"] == first["model"]["params"]
    assert again["test"]["pr_auc"] == first["test"]["pr_auc"]
    assert again["thresholds"] == first["thresholds"]


def test_test_period_is_scored_once_after_tuning(trained: dict[str, Any]) -> None:
    # the selected model is the best on validation, never chosen on test
    v = trained["metrics"]["validation"]["tuning"]
    best = max(v, key=lambda k: v[k]["val_pr_auc"])
    assert trained["metrics"]["model"]["family"] == best


def test_model_card_renders_from_bundle(trained: dict[str, Any]) -> None:
    from ml.report import render_model_card

    card = render_model_card(trained["bundle"])
    for heading in (
        "## 4. Time-based split",
        "## 9. Test-period results",
        "## 12. Fairness",
        "## 11. Ablations",
    ):
        assert heading in card
    assert "{" not in card.split("```json")[0]  # no unrendered placeholders before the params block


def test_grouped_reason_replaces_its_members(trained: dict[str, Any], dated: pd.DataFrame) -> None:
    model = load_bundle(trained["bundle"])
    features = trained["metrics"]["model"]["features"]
    records = to_records(dated.head(300), features)
    for r in model.score(records):
        names = [reason.feature for reason in r.reasons]
        assert "BasePolicy" not in names and "VehicleCategory" not in names
        for reason in r.reasons:
            if reason.feature == "coverage_and_vehicle":
                assert set(reason.value) == {"BasePolicy", "VehicleCategory"}
                assert " on a " in reason.sentence


def test_fairness_report_has_intervals_and_drivers(trained: dict[str, Any]) -> None:
    fair = json.loads((trained["bundle"] / "fairness.json").read_text())
    sex = fair["siu_referral"]["sex"]
    assert "min_max_ratio_ci" in sex and "gap_drivers" in sex
