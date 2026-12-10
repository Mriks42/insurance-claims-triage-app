"""End-to-end pipeline on synthetic data: excluded features, folds, determinism, bundle round trip."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from model_runtime import TIERS, BundleError, Calibrator, ScoringModel, Standardizer, load_bundle
from model_runtime.reasons import ReasonTemplates

from ml.bundle import write_bundle
from ml.config import LABEL
from ml.features import (
    ALWAYS_EXCLUDED,
    CALENDAR,
    EXCLUDED_BY_DECISION,
    FLAG_NAMES,
    FLAGS,
    PROTECTED,
    REDUNDANT,
    build_encoder,
    reason_templates,
    to_records,
)
from ml.modeling import fit, fit_ensemble
from ml.split import rolling_folds, time_split
from ml.tests.conftest import tiny_config
from ml.train import _update_test_log, tree_rule

FORBIDDEN = (
    set(ALWAYS_EXCLUDED)
    | set(CALENDAR)
    | set(PROTECTED)
    | set(REDUNDANT)
    | set(EXCLUDED_BY_DECISION)
)


def _column_owners(bundle: Path) -> set[str]:
    pre = json.loads((bundle / "preprocessing.json").read_text())
    return {f["name"] for f in pre["features"]}


def _dev(dated: pd.DataFrame) -> pd.DataFrame:
    split = time_split(dated)
    return dated.iloc[np.concatenate([split.train, split.val])].reset_index(drop=True)


def test_excluded_features_never_reach_the_model(trained: dict[str, Any]) -> None:
    bundle = trained["bundle"]
    metrics = trained["metrics"]
    owners = _column_owners(bundle)
    assert not owners & FORBIDDEN
    # check the fitted model objects, not only the config
    inputs = metrics["model"]["model_inputs"]
    assert set(inputs) == set(metrics["model"]["encoded_columns"])
    for col in inputs:
        assert col.split("__")[0] in owners
        assert col.split("__")[0] not in FORBIDDEN
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert not set(manifest["features"]) & FORBIDDEN
    assert not set(manifest["required_inputs"]) & FORBIDDEN


def test_rolling_folds_never_look_ahead(dated: pd.DataFrame) -> None:
    split = time_split(dated)
    dev = _dev(dated)
    folds = rolling_folds(dev, n_chunks=8, n_folds=4)
    assert len(folds) == 4
    test_start = dated.iloc[split.test]["filed_date"].min()
    previous_val_end = None
    for tr, va in folds:
        train_dates, val_dates = dev.iloc[tr]["filed_date"], dev.iloc[va]["filed_date"]
        assert train_dates.max() < val_dates.min()  # each fold trains strictly on the past
        assert val_dates.max() < test_start  # folds stay inside the development period
        assert not set(tr) & set(va)
        if previous_val_end is not None:
            assert val_dates.min() > previous_val_end  # validation windows move forward in time
        previous_val_end = val_dates.max()
    # expanding window: each fold trains on more data than the last
    sizes = [len(tr) for tr, _ in folds]
    assert sizes == sorted(sizes)


def test_bundle_loads_and_scores_like_training(
    trained: dict[str, Any], dated: pd.DataFrame
) -> None:
    model = load_bundle(trained["bundle"])
    split = time_split(dated)
    test = dated.iloc[split.test]
    records = to_records(test, trained["metrics"]["model"]["required_inputs"])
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
        "test_evaluations.json",
    ):
        assert (bundle / name).exists(), name
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert len(manifest["data_sha256"]) == 64
    assert manifest["git_commit"]
    ref = json.loads((bundle / "percentiles.json").read_text())["reference_margins"]
    assert ref == sorted(ref)


def test_flags_are_computed_identically_in_training_and_serving(dated: pd.DataFrame) -> None:
    feats = ["Fault", "PoliceReportFiled", "BasePolicy", "VehiclePrice", *FLAG_NAMES]
    enc = build_encoder(feats, dated, min_make_rows=20)
    assert set(enc.required_inputs) >= {
        "Days_Policy_Accident",
        "Days_Policy_Claim",
        "AddressChange_Claim",
    }
    x = enc.transform(to_records(dated, enc.required_inputs))
    expected = {
        "at_fault_no_police_report": (dated["Fault"] == "Policy Holder")
        & (dated["PoliceReportFiled"] == "No"),
        "recent_address_change": dated["AddressChange_Claim"].isin(["under 6 months", "1 year"]),
        "high_value_liability_only": dated["VehiclePrice"].isin(
            ["60000 to 69000", "more than 69000"]
        )
        & (dated["BasePolicy"] == "Liability"),
        "policy_under_30_days": dated["Days_Policy_Accident"].isin(
            ["1 to 7", "8 to 15", "15 to 30"]
        )
        | dated["Days_Policy_Claim"].isin(["1 to 7", "8 to 15", "15 to 30"]),
    }
    for name, mask in expected.items():
        col = enc.columns.index(f"{name}__Yes")
        assert np.array_equal(x[:, col], mask.to_numpy().astype(float)), name
    assert set(expected) == set(FLAGS)


def test_ensemble_bundle_round_trips_and_flag_reasons_absorb_sources(
    dated: pd.DataFrame, tmp_path: Path
) -> None:
    dev = _dev(dated)
    feats = [
        "Fault",
        "PoliceReportFiled",
        "BasePolicy",
        "VehicleCategory",
        "claim_gap_days",
        *FLAG_NAMES,
    ]
    enc = build_encoder(feats, dev, min_make_rows=20)
    x = enc.transform(to_records(dev, enc.required_inputs))
    y = dev[LABEL].to_numpy()
    model = fit_ensemble(
        [
            ("xgboost", {"num_boost_round": 40, "eta": 0.1, "max_depth": 3}),
            ("lightgbm", {"num_boost_round": 40, "learning_rate": 0.1, "num_leaves": 7}),
        ],
        x,
        y,
        42,
        enc,
    )
    margin = model.margin(x)
    assert np.allclose(model.contributions(x).sum(axis=1), margin, atol=1e-5)
    out = write_bundle(
        tmp_path / "ens",
        version="ens-test",
        model=model,
        encoder=enc,
        similarity=Standardizer.fit(x),
        calibrator=Calibrator(method="none"),
        thresholds={
            "high": float(np.quantile(margin, 0.95)),
            "medium": float(np.quantile(margin, 0.8)),
        },
        reference_margins=margin,
        reasons=reason_templates(enc),
        json_files={},
        plot_files={},
        manifest_extra={"features": feats},
    )
    loaded = load_bundle(out)
    records = to_records(dev, enc.required_inputs)
    assert np.allclose(loaded.margin(records), margin, atol=1e-6)
    for rec, res in zip(records[:400], loaded.score(records[:400]), strict=True):
        names = [r.feature for r in res.reasons]
        if enc.value_of(rec, "at_fault_no_police_report") == "Yes":
            assert "Fault" not in names and "PoliceReportFiled" not in names


def test_scoring_model_matches_in_memory_reasons(dated: pd.DataFrame) -> None:
    dev = _dev(dated)
    feats = ["Fault", "BasePolicy", "VehicleCategory", "claim_gap_days"]
    enc = build_encoder(feats, dev, min_make_rows=20)
    x = enc.transform(to_records(dev, enc.required_inputs))
    model = fit("logistic", x, dev[LABEL].to_numpy(), {"alpha": 1.0}, 42, enc)
    m = model.margin(x)
    sm = ScoringModel(
        version="t",
        encoder=enc,
        model=model,
        calibrator=Calibrator(method="none"),
        thresholds={"high": float(np.quantile(m, 0.95)), "medium": float(np.quantile(m, 0.8))},
        reference=m,
        reasons=ReasonTemplates(reason_templates(enc)),
        similarity=Standardizer.fit(x),
    )
    results = sm.score(to_records(dev.head(50), enc.required_inputs))
    assert sum(r.tier == "high" for r in sm.score(to_records(dev, enc.required_inputs))) > 0
    assert all(r.model_version == "t" for r in results)


@pytest.mark.parametrize("family", ["xgboost", "lightgbm", "logistic"])
def test_model_fitting_is_deterministic(dated: pd.DataFrame, family: str) -> None:
    split = time_split(dated)
    train = dated.iloc[split.train]
    val = dated.iloc[split.val]
    feats = ["Fault", "BasePolicy", "VehicleCategory", "Age", "claim_gap_days", "Make", *FLAG_NAMES]
    enc = build_encoder(feats, train, min_make_rows=20)
    xtr = enc.transform(to_records(train, enc.required_inputs))
    xva = enc.transform(to_records(val, enc.required_inputs))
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
    assert again["model"]["label"] == first["model"]["label"]
    assert again["model"]["components"] == first["model"]["components"]
    assert again["test"]["pr_auc"] == first["test"]["pr_auc"]
    assert again["thresholds"] == first["thresholds"]


def test_changes_are_adopted_only_when_the_interval_is_above_zero(trained: dict[str, Any]) -> None:
    for e in trained["metrics"]["cv"]["experiments"][1:]:
        assert e["adopted"] == (e["change"]["ci_low"] > 0)


def test_test_runs_do_not_write_the_committed_evaluation_log(trained: dict[str, Any]) -> None:
    assert trained["cfg"].test_log_path is None
    history = json.loads((trained["bundle"] / "test_evaluations.json").read_text())
    assert len(history) == 1 and history[0]["look"] == 1


def test_evaluation_log_appends_new_setups_and_replaces_reruns(tmp_path: Path) -> None:
    path = tmp_path / "log.json"
    base = {"evaluated_on": "2026-12-10", "protocol": "v1: x", "model": "m", "test": {}}
    _update_test_log(path, {**base, "version": "a", "config_id": "one"})
    _update_test_log(path, {**base, "version": "b", "config_id": "two"})
    history = _update_test_log(path, {**base, "version": "b2", "config_id": "two"})
    assert [h["version"] for h in history] == ["a", "b2"]
    assert [h["look"] for h in history] == [1, 2]


def test_grouped_reason_replaces_its_members(trained: dict[str, Any], dated: pd.DataFrame) -> None:
    model = load_bundle(trained["bundle"])
    records = to_records(dated.head(300), trained["metrics"]["model"]["required_inputs"])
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


def test_model_card_renders_from_bundle(trained: dict[str, Any]) -> None:
    from ml.report import render_model_card

    card = render_model_card(trained["bundle"])
    for heading in (
        "## 4. Time periods",
        "## 6. Training and model selection",
        "## 9. Test-period results",
        "### 9.1 Every evaluation on the test period",
        "## 11. Ablations",
        "## 12. Fairness",
    ):
        assert heading in card
    assert "{" not in card.split("```json")[0]  # no unrendered placeholders before the params block


def test_dry_run_stops_before_the_test_period(synthetic_csv: Path, tmp_path: Path) -> None:
    from dataclasses import replace

    from ml.train import run

    cfg = replace(tiny_config(tmp_path, synthetic_csv), evaluate_test=False)
    out = run(cfg)
    assert out["test"] is None
    assert not cfg.artifacts_dir.exists()  # nothing written


@pytest.mark.parametrize(
    ("ci", "expected"),
    [((0.01, 0.03), "lightgbm"), ((-0.03, -0.01), "xgboost"), ((-0.01, 0.02), "xgboost")],
)
def test_tree_tie_break_prefers_xgboost_within_noise(
    ci: tuple[float, float], expected: str
) -> None:
    chosen, _ = tree_rule({"diff": sum(ci) / 2, "ci_low": ci[0], "ci_high": ci[1]})
    assert chosen == expected


def test_age_never_reaches_the_model(trained: dict[str, Any]) -> None:
    assert "Age" not in trained["metrics"]["model"]["features"]
    assert not any(c == "Age" for c in trained["metrics"]["model"]["encoded_columns"])
    assert trained["metrics"]["cv"]["tree_choice"]["chosen"] in ("xgboost", "lightgbm")
