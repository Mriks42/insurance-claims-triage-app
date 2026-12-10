"""Train the fraud model end to end: `python -m ml.train` (or `make train`).

Protocol v2 (agreed after the first test-period evaluation, see ml/test_evaluations.json):
  1. validate data and report issues
  2. rebuild filed dates; split train / validation / test by filed date. Train + validation
     form the development period; the test period stays sealed until step 8
  3. rolling time folds inside the development period: 8 date-aligned chunks, and each of the
     last 4 is validated on with everything before it as training data
  4. tune logistic / XGBoost / LightGBM on mean fold PR-AUC, and decide on Age (Q1)
  5. try, in order, adopting each only if its paired 95% interval is above zero:
     a constrained search space, the guideline flags, an XGBoost + LightGBM average
  6. calibration, tier thresholds and the percentile reference from out-of-fold scores
  7. ablations, each variant re-tuned on the same folds with the same budget
  8. refit the chosen setup on the whole development period and evaluate on the test period;
     the evaluation is appended to ml/test_evaluations.json
  9. baseline, random-split comparison, fairness, examples, bundle (reloaded with the scorer
     runtime to check identical scores), MLflow, docs/MODEL_CARD.md, ml/artifacts/LATEST
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import math
import tempfile
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from model_runtime import Encoder, ScoringModel, Standardizer, load_bundle
from model_runtime.models import EnsembleModel, MarginModel, sigmoid
from model_runtime.reasons import ReasonTemplates
from sklearn.model_selection import train_test_split

from ml import evaluate as ev
from ml.bundle import bundle_size_mb, git_commit, make_version, write_bundle
from ml.calibration import choose_calibrator
from ml.config import LABEL, TrainConfig
from ml.data import clean, data_issues, file_sha256, load_raw, validate_raw
from ml.dates import add_dates, gap_summary
from ml.fairness import fairness_report
from ml.features import (
    ALWAYS_EXCLUDED,
    CALENDAR,
    CANDIDATE_FEATURES,
    FLAG_NAMES,
    NO_SENTENCE,
    NOT_KNOWN_AT_FILING,
    PROTECTED,
    REDUNDANT,
    build_encoder,
    reason_templates,
    to_records,
)
from ml.modeling import (
    Fold,
    TunedModel,
    cv_margins,
    cv_score,
    fit,
    fit_ensemble,
    model_feature_names,
    tune,
)
from ml.split import fold_report, label_drift, rolling_folds, split_report, time_split

log = logging.getLogger("ml.train")
FAMILIES = ("logistic", "xgboost", "lightgbm")
TREES = ("xgboost", "lightgbm")
FAMILY_LABEL = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "logistic": "Logistic regression"}
PROTOCOL = (
    "v2.1: tuned on 4 rolling time folds inside the development period (train + validation); "
    "changes adopted only when their paired 95% interval is above zero; final model refit on "
    "the whole development period; Age excluded on fairness grounds; XGBoost preferred when "
    "XGBoost and LightGBM are within noise"
)


def tree_rule(lightgbm_minus_xgboost: dict[str, float]) -> tuple[str, str]:
    """Pick between the two tree families. A clear winner wins; within noise, XGBoost is preferred
    (depth-wise trees gave smoother, steadier effects on this data than leaf-wise LightGBM)."""
    if lightgbm_minus_xgboost["ci_low"] > 0:
        return "lightgbm", "LightGBM is better beyond noise"
    if lightgbm_minus_xgboost["ci_high"] < 0:
        return "xgboost", "XGBoost is better beyond noise"
    return "xgboost", "within noise, so XGBoost is preferred (agreed tie-break)"


class StopTraining(RuntimeError):
    """Raised when a pre-agreed stop condition is hit (e.g. too few test frauds)."""


class Dev:
    """Encoder fitted on the development period, the fold matrices, and the test matrix."""

    def __init__(
        self,
        features: list[str],
        dev: pd.DataFrame,
        test: pd.DataFrame,
        fold_idx: list[tuple[np.ndarray, np.ndarray]],
        min_make_rows: int,
    ):
        self.features = features
        self.encoder: Encoder = build_encoder(features, dev, min_make_rows)
        self.y_dev = dev[LABEL].to_numpy().astype(int)
        self.x_dev = self.encoder.transform(to_records(dev, self.encoder.required_inputs))
        self.x_test = self.encoder.transform(to_records(test, self.encoder.required_inputs))
        self.folds = [
            Fold(self.x_dev[tr], self.y_dev[tr], self.x_dev[va], self.y_dev[va])
            for tr, va in fold_idx
        ]


@dataclass
class Setup:
    """A candidate way to build the model: features, search space, tuned params, single or average."""

    features: list[str]
    space: str
    tuned: dict[str, TunedModel]
    kind: str  # single | ensemble
    tree: str = "xgboost"  # the tree family picked by tree_rule
    choice: dict[str, Any] = field(default_factory=dict)

    def best_tree(self) -> TunedModel:
        return self.tuned[self.tree]

    def components(self) -> list[tuple[str, dict[str, Any]]]:
        if self.kind == "ensemble":
            return [(f, self.tuned[f].params) for f in TREES]
        best = self.best_tree()
        return [(best.family, best.params)]

    def label(self) -> str:
        base = (
            "XGBoost + LightGBM average"
            if self.kind == "ensemble"
            else FAMILY_LABEL[self.best_tree().family]
        )
        flags = " + guideline flags" if any(f in self.features for f in FLAG_NAMES) else ""
        return f"{base}, {self.space} search{flags}"


def _tune_families(
    dev: Dev, cfg: TrainConfig, space: str, families: tuple[str, ...]
) -> dict[str, TunedModel]:
    out = {}
    for family in families:
        t0 = time.time()
        out[family] = tune(
            family, dev.folds, dev.encoder, trials=cfg.optuna_trials, seed=cfg.seed, space=space
        )
        log.info(
            "    %-8s %-11s CV PR-AUC %.4f (%d trials, %.0fs)",
            family,
            space if family != "logistic" else "grid",
            out[family].val_pr_auc,
            out[family].trials,
            time.time() - t0,
        )
    return out


def _setup_margins(setup: Setup, dev: Dev, seed: int) -> list[np.ndarray]:
    per_component = [cv_margins(f, p, dev.folds, seed, dev.encoder) for f, p in setup.components()]
    return [np.mean([c[k] for c in per_component], axis=0) for k in range(len(dev.folds))]


def _fit_final(
    setup: Setup, x: np.ndarray, y: np.ndarray, seed: int, encoder: Encoder
) -> MarginModel:
    comps = setup.components()
    if setup.kind == "ensemble":
        return fit_ensemble(comps, x, y, seed, encoder)
    family, params = comps[0]
    return fit(family, x, y, params, seed, encoder)


def run(cfg: TrainConfig) -> dict[str, Any]:
    started = time.time()
    commit = git_commit()  # stamp the code as it was when training started
    # ---------------------------------------------------------------- 1. data
    raw = load_raw(cfg.data_path)
    data_sha = file_sha256(cfg.data_path)
    schema_failures = validate_raw(raw)
    issues = data_issues(raw)
    df = add_dates(clean(raw))
    log.info(
        "Data: %d rows as delivered, %d after cleaning, %d fraud (%.2f%%)",
        len(raw),
        len(df),
        int(df[LABEL].sum()),
        100 * df[LABEL].mean(),
    )

    # ---------------------------------------------------------------- 2. split
    split = time_split(df, cfg.split_fractions)
    split_rep = split_report(df, split)
    split_rep["dropped_rows"] = len(raw) - len(df)
    split_rep["gap_summary"] = gap_summary(df)
    drift = label_drift(df)
    for name, s in split_rep["splits"].items():
        log.info(
            "  %-5s %s → %s  rows=%5d  fraud=%4d (%.2f%%)",
            name,
            s["start"],
            s["end"],
            s["rows"],
            s["fraud"],
            100 * s["fraud_rate"],
        )
    test_fraud = split_rep["splits"]["test"]["fraud"]
    if test_fraud < cfg.min_test_positives:
        raise StopTraining(
            f"Test period has {test_fraud} fraud cases (< {cfg.min_test_positives}); PR-AUC would be "
            "unstable. Proposed alternative: rolling-origin evaluation over several later windows."
        )
    dev_df = df.iloc[np.concatenate([split.train, split.val])].reset_index(drop=True)
    test_df = df.iloc[split.test].reset_index(drop=True)
    yt = test_df[LABEL].to_numpy().astype(int)

    # ---------------------------------------------------------------- 3. rolling folds
    fold_idx = rolling_folds(dev_df, cfg.cv_chunks, cfg.cv_folds)
    folds_rep = fold_report(dev_df, fold_idx)
    for f in folds_rep:
        log.info(
            "  fold %d: train → %s (%d rows), validate %s → %s (%d rows, %d fraud)",
            f["fold"],
            f["train_end"],
            f["train_rows"],
            f["val_start"],
            f["val_end"],
            f["val_rows"],
            f["val_fraud"],
        )

    def dev_for(features: list[str]) -> Dev:
        return Dev(features, dev_df, test_df, fold_idx, cfg.min_make_rows)

    # ---------------------------------------------------------------- 4. tune
    candidate = list(CANDIDATE_FEATURES)
    age_decision = {
        "decision": "excluded",
        "decided_on": "2026-12-10",
        "reason": (
            "fairness: its effect was jagged noise, 'age not recorded' was heavily over-referred, and "
            "age-based reasons can't be defended; overrides the M0 rule of keeping Age if it adds 0.01 "
            "or more PR-AUC"
        ),
    }
    log.info("Tuning on %d candidate features (wide search; Age excluded)", len(candidate))
    dev_cur = dev_for(candidate)
    ys = [f.y_val for f in dev_cur.folds]

    def make_setup(
        features: list[str], space: str, tuned: dict[str, TunedModel], kind: str, dev: Dev
    ) -> Setup:
        mx = cv_margins("xgboost", tuned["xgboost"].params, dev.folds, cfg.seed, dev.encoder)
        mlg = cv_margins("lightgbm", tuned["lightgbm"].params, dev.folds, cfg.seed, dev.encoder)
        diff = ev.paired_cv_diff(ys, mlg, mx, cfg.bootstrap, cfg.seed)
        tree, why = tree_rule(diff)
        log.info(
            "    trees: LightGBM − XGBoost %+.4f (95%% CI %+.4f to %+.4f) → %s (%s)",
            diff["diff"],
            diff["ci_low"],
            diff["ci_high"],
            FAMILY_LABEL[tree],
            why,
        )
        choice = {
            "xgboost_cv_pr_auc": round(cv_score(dev.folds, mx), 4),
            "lightgbm_cv_pr_auc": round(cv_score(dev.folds, mlg), 4),
            "lightgbm_minus_xgboost": diff,
            "chosen": tree,
            "why": why,
        }
        return Setup(features, space, tuned, kind, tree, choice)

    current = make_setup(
        candidate, "wide", _tune_families(dev_cur, cfg, "wide", FAMILIES), "single", dev_cur
    )
    tuned_cand = current.tuned
    cur_m = _setup_margins(current, dev_cur, cfg.seed)

    # ---------------------------------------------------------------- 5. improvements
    experiments: list[dict[str, Any]] = [
        {
            "step": "Starting point",
            "setup": current.label(),
            "cv_pr_auc": round(cv_score(dev_cur.folds, cur_m), 4),
        }
    ]

    def consider(step: str, cand: Setup, cand_dev: Dev) -> None:
        nonlocal current, dev_cur, cur_m
        cand_m = _setup_margins(cand, cand_dev, cfg.seed)
        diff = ev.paired_cv_diff(ys, cand_m, cur_m, cfg.bootstrap, cfg.seed)
        adopt = diff["ci_low"] > 0
        experiments.append(
            {
                "step": step,
                "setup": cand.label(),
                "cv_pr_auc": round(cv_score(cand_dev.folds, cand_m), 4),
                "compared_with": current.label(),
                "compared_cv_pr_auc": round(cv_score(dev_cur.folds, cur_m), 4),
                "change": diff,
                "adopted": adopt,
            }
        )
        log.info(
            "  %-28s CV PR-AUC %.4f vs %.4f (Δ %+.4f, 95%% CI %+.4f to %+.4f) → %s",
            step,
            experiments[-1]["cv_pr_auc"],
            experiments[-1]["compared_cv_pr_auc"],
            diff["diff"],
            diff["ci_low"],
            diff["ci_high"],
            "adopted" if adopt else "not adopted",
        )
        if adopt:
            current, dev_cur, cur_m = cand, cand_dev, cand_m

    log.info("Trying a constrained search space")
    tuned_c = _tune_families(dev_cur, cfg, "constrained", TREES)
    consider(
        "Constrained search space",
        make_setup(
            current.features,
            "constrained",
            {**tuned_c, "logistic": current.tuned["logistic"]},
            current.kind,
            dev_cur,
        ),
        dev_cur,
    )

    log.info("Trying the guideline flags")
    feats_f = current.features + list(FLAG_NAMES)
    dev_f = dev_for(feats_f)
    consider(
        "Add guideline flags",
        make_setup(
            feats_f,
            current.space,
            _tune_families(dev_f, cfg, current.space, FAMILIES),
            current.kind,
            dev_f,
        ),
        dev_f,
    )

    log.info("Trying an XGBoost + LightGBM average")
    consider("Average XGBoost and LightGBM", replace(current, kind="ensemble"), dev_cur)
    log.info("Chosen: %s", current.label())

    # ---------------------------------------------------------------- 6. calibration and tiers (out-of-fold)
    oof_m = np.concatenate(cur_m)
    oof_y = np.concatenate(ys)
    calibrator, calib_info = choose_calibrator(oof_m, oof_y, cfg.seed)
    share_high, share_med = cfg.tier_shares["high"], cfg.tier_shares["medium"]
    thresholds: dict[str, Any] = {
        "high": float(np.quantile(oof_m, 1 - share_high)),
        "medium": float(np.quantile(oof_m, 1 - share_high - share_med)),
        "basis": "raw model score (log-odds) from out-of-fold predictions over the 4 time folds",
        "target_shares": {
            "high": share_high,
            "medium": share_med,
            "low": round(1 - share_high - share_med, 4),
        },
    }
    base_tuned = current.tuned["logistic"]
    base_m = cv_margins("logistic", base_tuned.params, dev_cur.folds, cfg.seed, dev_cur.encoder)
    cv_summary: dict[str, Any] = {
        "folds": folds_rep,
        "per_fold_pr_auc": [round(ev.pr_auc(y, m), 4) for y, m in zip(ys, cur_m, strict=True)],
        "mean_pr_auc": round(cv_score(dev_cur.folds, cur_m), 4),
        "baseline_per_fold_pr_auc": [
            round(ev.pr_auc(y, m), 4) for y, m in zip(ys, base_m, strict=True)
        ],
        "baseline_mean_pr_auc": round(cv_score(dev_cur.folds, base_m), 4),
        "chosen_minus_baseline": ev.paired_cv_diff(ys, cur_m, base_m, cfg.bootstrap, cfg.seed),
        "experiments": experiments,
        "tree_choice": current.choice,
        "tuning_candidate_set": {k: round(v.val_pr_auc, 4) for k, v in tuned_cand.items()},
        "tuning": {
            k: {
                "cv_pr_auc": round(v.val_pr_auc, 4),
                "params": v.params,
                "trials": v.trials,
                "space": v.space,
            }
            for k, v in current.tuned.items()
        },
        "calibration": {**calib_info, "fitted_on": "pooled out-of-fold scores"},
    }

    # ---------------------------------------------------------------- 7. ablations (re-tuned per variant)
    abl_family = current.best_tree().family
    ref_m = cv_margins(
        abl_family, current.tuned[abl_family].params, dev_cur.folds, cfg.seed, dev_cur.encoder
    )
    feats = current.features
    ablation_defs = {
        "add_calendar": (
            "Add calendar features (accident/claim month, week, weekday)",
            feats + list(CALENDAR),
        ),
        "add_sex_marital": ("Add Sex and MaritalStatus", feats + list(PROTECTED)),
        "toggle_age": (
            "Add Age back" if "Age" not in feats else "Remove Age",
            [*feats, "Age"] if "Age" not in feats else [f for f in feats if f != "Age"],
        ),
        "add_supplements": (
            "Add NumberOfSuppliments (unknown at filing)",
            feats + list(NOT_KNOWN_AT_FILING),
        ),
        "remove_make": ("Remove vehicle make", [f for f in feats if f != "Make"]),
        "remove_claim_gap": (
            "Remove accident-to-claim gap",
            [f for f in feats if f != "claim_gap_days"],
        ),
    }
    log.info("Ablations (%s, re-tuned per variant)", FAMILY_LABEL[abl_family])
    ablations = []
    for key, (label, fs) in ablation_defs.items():
        da = dev_for(fs)
        ta = tune(
            abl_family,
            da.folds,
            da.encoder,
            trials=cfg.optuna_trials,
            seed=cfg.seed,
            space=current.space,
        )
        am = cv_margins(abl_family, ta.params, da.folds, cfg.seed, da.encoder)
        diff = ev.paired_cv_diff(ys, am, ref_m, cfg.bootstrap, cfg.seed)
        ablations.append(
            {
                "key": key,
                "label": label,
                "features": len(fs),
                "cv_pr_auc": round(cv_score(da.folds, am), 4),
                "change_vs_final": diff,
            }
        )
        log.info("  %-18s CV PR-AUC %.4f (Δ %+.4f)", key, ablations[-1]["cv_pr_auc"], diff["diff"])
    ablation_reference = {
        "family": abl_family,
        "cv_pr_auc": round(cv_score(dev_cur.folds, ref_m), 4),
    }

    # ---------------------------------------------------------------- 8. final fit and test period
    encoder = dev_cur.encoder
    model = _fit_final(current, dev_cur.x_dev, dev_cur.y_dev, cfg.seed, encoder)
    baseline = fit("logistic", dev_cur.x_dev, dev_cur.y_dev, base_tuned.params, cfg.seed, encoder)
    similarity = Standardizer.fit(dev_cur.x_dev)
    reasons = reason_templates(encoder)
    scoring = ScoringModel(
        version="in-memory",
        encoder=encoder,
        model=model,
        calibrator=calibrator,
        thresholds=thresholds,
        reference=oof_m,
        reasons=ReasonTemplates(reasons),
        similarity=similarity,
    )
    cv_summary["oof_tiers"] = ev.tier_table(oof_y, scoring.tier_of(oof_m))
    if not cfg.evaluate_test:
        log.info("Test period sealed (dry run): stopping before evaluation; nothing written")
        return {
            "version": cfg.version,
            "model": {"label": current.label()},
            "cv": cv_summary,
            "age_decision": age_decision,
            "ablations": ablations,
            "test": None,
        }

    log.info("Evaluating on the test period")
    x_test = dev_cur.x_test
    test_margin = model.margin(x_test)
    test_prob = calibrator(test_margin)
    test_base = baseline.margin(x_test)
    test_tiers = scoring.tier_of(test_margin)
    pr = ev.bootstrap_ci(yt, test_margin, ev.pr_auc, cfg.bootstrap, cfg.seed)
    half_width = (pr["ci_high"] - pr["ci_low"]) / 2
    test_metrics: dict[str, Any] = {
        "rows": len(yt),
        "fraud": int(yt.sum()),
        "base_rate": round(float(yt.mean()), 4),
        "pr_auc": pr,
        "pr_auc_ci_half_width": round(half_width, 4),
        "pr_auc_ci_stable": half_width <= cfg.max_ci_half_width,
        "roc_auc": ev.bootstrap_ci(yt, test_margin, ev.roc_auc, cfg.bootstrap, cfg.seed),
        "top_5pct": ev.top_share(yt, test_margin, 0.05),
        "top_20pct": ev.top_share(yt, test_margin, 0.20),
        "at_thresholds": {
            "high": ev.flagged_metrics(yt, np.asarray(test_tiers) == "high"),
            "high_or_medium": ev.flagged_metrics(yt, np.asarray(test_tiers) != "low"),
        },
        "tiers": ev.tier_table(yt, test_tiers),
        "brier_uncalibrated": ev.brier(yt, sigmoid(test_margin)),
        "brier_calibrated": ev.brier(yt, test_prob),
        "calibration_bins": {
            "uncalibrated": ev.calibration_bins(yt, sigmoid(test_margin)),
            "calibrated": ev.calibration_bins(yt, test_prob),
        },
        "baseline": {
            "pr_auc": ev.bootstrap_ci(yt, test_base, ev.pr_auc, cfg.bootstrap, cfg.seed),
            "roc_auc": ev.bootstrap_ci(yt, test_base, ev.roc_auc, cfg.bootstrap, cfg.seed),
            "top_5pct": ev.top_share(yt, test_base, 0.05),
            "top_20pct": ev.top_share(yt, test_base, 0.20),
        },
        "final_minus_baseline_pr_auc": ev.paired_bootstrap_diff(
            yt, test_margin, test_base, ev.pr_auc, cfg.bootstrap, cfg.seed
        ),
    }
    log.info(
        "  test PR-AUC %.4f [%.4f, %.4f], ROC-AUC %.4f; baseline PR-AUC %.4f",
        pr["value"],
        pr["ci_low"],
        pr["ci_high"],
        test_metrics["roc_auc"]["value"],
        test_metrics["baseline"]["pr_auc"]["value"],
    )

    # ---------------------------------------------------------------- 9. comparisons and reporting
    random_split = _random_split(df, current, cfg, pr["value"])
    log.info(
        "  random split PR-AUC %.4f ± %.4f vs time split %.4f",
        random_split["pr_auc_mean"],
        random_split["pr_auc_sd"],
        pr["value"],
    )

    contrib = scoring.feature_contributions(x_test)
    fairness = fairness_report(
        test_df,
        test_tiers,
        min_size=cfg.min_group_size,
        min_refs=cfg.min_group_referrals,
        contributions=contrib,
        bootstrap=cfg.bootstrap,
        seed=cfg.seed,
    )
    mean_abs = {k: round(float(np.abs(v).mean()), 4) for k, v in contrib.items()}
    importance = [
        {"feature": k, "mean_abs_contribution": mean_abs[k]}
        for k in sorted(mean_abs, key=lambda k: -mean_abs[k])
    ]
    examples = _examples(test_df, encoder, scoring, test_margin)

    version = cfg.version or make_version(commit)
    plots_dir = Path(tempfile.mkdtemp(prefix="ml-plots-"))
    ev.plot_pr_curves(
        {f"Final ({current.label()})": (yt, test_margin), "Baseline (logistic)": (yt, test_base)},
        float(yt.mean()),
        plots_dir / "pr_curve_test.png",
    )
    ev.plot_calibration(test_metrics["calibration_bins"], plots_dir / "calibration_test.png")
    plot_files = {
        "pr_curve_test.png": plots_dir / "pr_curve_test.png",
        "calibration_test.png": plots_dir / "calibration_test.png",
    }
    tree = model.components[0][2] if isinstance(model, EnsembleModel) else model
    shap_plot = _shap_summary(tree, x_test, encoder.columns, plots_dir / "shap_summary_test.png")
    if shap_plot:
        plot_files["shap_summary_test.png"] = shap_plot

    components = current.components()
    model_info = {
        "kind": current.kind,
        "label": current.label(),
        "space": current.space,
        "components": [{"family": f, "params": p} for f, p in components],
        "family": components[0][0] if current.kind == "single" else "ensemble",
        "params": components[0][1] if current.kind == "single" else None,
        "features": current.features,
        "required_inputs": encoder.required_inputs,
        "encoded_columns": encoder.columns,
        "model_inputs": _model_inputs(model, encoder.columns),
        "trained_on": "development period (train + validation)",
    }
    excluded = {
        "always": list(ALWAYS_EXCLUDED),
        "calendar_default": list(CALENDAR),
        "protected_default": list(PROTECTED),
        "redundant": list(REDUNDANT),
        "not_known_at_filing": list(NOT_KNOWN_AT_FILING),
        "no_plain_sentence": list(NO_SENTENCE),
        "age": [] if "Age" in current.features else ["Age"],
    }
    evaluation = _evaluation_entry(version, commit, current, test_metrics)
    history = _update_test_log(cfg.test_log_path, evaluation)
    metrics = {
        "version": version,
        "protocol": PROTOCOL,
        "model": model_info,
        "excluded_features": excluded,
        "age_decision": age_decision,
        "cv": cv_summary,
        "thresholds": thresholds,
        "ablation_reference": ablation_reference,
        "ablations": ablations,
        "test": test_metrics,
        "random_split": random_split,
        "importance": importance,
        "examples": examples,
        "label_drift": drift,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
    }
    out_dir = cfg.artifacts_dir / version
    write_bundle(
        out_dir,
        version=version,
        model=model,
        encoder=encoder,
        similarity=similarity,
        calibrator=calibrator,
        thresholds=thresholds,
        reference_margins=oof_m,
        reasons=reasons,
        json_files={
            "metrics.json": metrics,
            "fairness.json": fairness,
            "split_report.json": split_rep,
            "data_issues.json": {"schema_failures": schema_failures, "issues": issues},
            "test_evaluations.json": history,
        },
        plot_files=plot_files,
        manifest_extra={
            "git_commit": commit,
            "data_sha256": data_sha,
            "data_rows": len(raw),
            "features": current.features,
            "required_inputs": encoder.required_inputs,
            "seed": cfg.seed,
        },
    )
    loaded = load_bundle(out_dir)
    reloaded = loaded.margin(to_records(test_df, encoder.required_inputs))
    if not np.allclose(reloaded, test_margin, atol=1e-6):
        raise RuntimeError("Bundle reload changed test scores")
    log.info(
        "Bundle %s written (%.2f MB) and verified by reloading", out_dir, bundle_size_mb(out_dir)
    )

    if cfg.mlruns_dir is not None:
        log.info("MLflow run %s", _track(cfg, version, metrics, out_dir))
    if not cfg.fast:
        (cfg.artifacts_dir / "LATEST").write_text(version + "\n")
        if cfg.model_card_path is not None:
            from ml.report import render_model_card

            cfg.model_card_path.write_text(render_model_card(out_dir))
            log.info("Wrote %s", cfg.model_card_path)
    log.info("Done in %.0fs", time.time() - started)
    return metrics


def _model_inputs(model: MarginModel, columns: list[str]) -> list[str]:
    if isinstance(model, EnsembleModel):
        names: list[str] = []
        for _, _, m in model.components:
            names.extend(n for n in model_feature_names(m, columns) if n not in names)
        return names
    return model_feature_names(model, columns)


def _random_split(
    df: pd.DataFrame, setup: Setup, cfg: TrainConfig, time_pr: float
) -> dict[str, Any]:
    """Same setup trained on a random 85% and tested on a random 15% (stratified)."""
    runs = []
    for s in cfg.random_split_seeds:
        tr, te = train_test_split(df, test_size=0.15, stratify=df[LABEL], random_state=s)
        enc = build_encoder(setup.features, tr, cfg.min_make_rows)
        xtr = enc.transform(to_records(tr, enc.required_inputs))
        xte = enc.transform(to_records(te, enc.required_inputs))
        ytr, yte = tr[LABEL].to_numpy().astype(int), te[LABEL].to_numpy().astype(int)
        m = _fit_final(setup, xtr, ytr, cfg.seed, enc).margin(xte)
        runs.append(
            {
                "seed": s,
                "rows": len(te),
                "fraud": int(yte.sum()),
                "pr_auc": round(ev.pr_auc(yte, m), 4),
                "roc_auc": round(ev.roc_auc(yte, m), 4),
            }
        )
    rp = np.array([r["pr_auc"] for r in runs])
    return {
        "runs": runs,
        "pr_auc_mean": round(float(rp.mean()), 4),
        "pr_auc_sd": round(float(rp.std(ddof=1)) if len(rp) > 1 else 0.0, 4),
        "roc_auc_mean": round(float(np.mean([r["roc_auc"] for r in runs])), 4),
        "time_split_pr_auc": time_pr,
        "gap_pr_auc": round(float(rp.mean()) - time_pr, 4),
    }


def _evaluation_entry(version: str, commit: str, setup: Setup, t: dict[str, Any]) -> dict[str, Any]:
    config = {
        "protocol": PROTOCOL,
        "setup": setup.label(),
        "features": setup.features,
        "components": setup.components(),
    }
    return {
        "evaluated_on": dt.date.today().isoformat(),
        "version": version,
        "git_commit": commit,
        "config_id": hashlib.sha256(
            json.dumps(config, sort_keys=True, default=str).encode()
        ).hexdigest()[:12],
        "protocol": PROTOCOL,
        "model": setup.label(),
        "test": {
            "pr_auc": t["pr_auc"],
            "roc_auc": t["roc_auc"],
            "precision_top_5pct": t["top_5pct"]["precision"],
            "recall_top_20pct": t["top_20pct"]["recall"],
            "high_tier_fraud_rate": next(
                r["fraud_rate"] for r in t["tiers"] if r["tier"] == "high"
            ),
            "baseline_pr_auc": t["baseline"]["pr_auc"]["value"],
        },
    }


def _update_test_log(path: Path | None, entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Record this test-period evaluation. A rerun of an identical setup replaces its own entry
    (it is the same look, deterministically reproduced) instead of counting as a new one."""
    history: list[dict[str, Any]] = json.loads(path.read_text()) if path and path.exists() else []
    history = [h for h in history if h.get("config_id") != entry["config_id"]] + [entry]
    for i, h in enumerate(history, start=1):
        h["look"] = i
    if path is not None:
        path.write_text(json.dumps(history, indent=2) + "\n")
    return history


def _examples(
    test: pd.DataFrame, encoder: Encoder, scoring: ScoringModel, margin: np.ndarray
) -> list[dict[str, Any]]:
    """Five test-period claims across the score range, with their plain-English reasons."""
    order = np.argsort(-margin, kind="stable")
    n = len(order)
    picks = [
        ("Highest score", 0),
        ("Top 3%", math.floor(0.03 * n)),
        ("Top 10%", math.floor(0.10 * n)),
        ("Top 17%", math.floor(0.17 * n)),
        ("Median", n // 2),
    ]
    out = []
    for label, rank in picks:
        i = int(order[rank])
        rec = to_records(test.iloc[[i]], encoder.required_inputs)[0]
        res = scoring.score([rec])[0]
        out.append(
            {
                "label": label,
                "tier": res.tier,
                "percentile": res.percentile,
                "reasons": [r.sentence for r in res.reasons],
                "inputs": rec,
                "actual_fraud": int(test.iloc[i][LABEL]),
            }
        )
    return out


def _shap_summary(model: MarginModel, x: np.ndarray, columns: list[str], path: Path) -> Path | None:
    if model.model_type not in ("xgboost", "lightgbm"):
        return None
    try:
        import matplotlib.pyplot as plt
        import shap

        booster = getattr(model, "booster")  # noqa: B009
        values = shap.TreeExplainer(booster).shap_values(x)
        if isinstance(values, list):  # older LightGBM output: one array per class
            values = values[-1]
        shap.summary_plot(values, x, feature_names=columns, show=False, max_display=20)
        plt.tight_layout()
        plt.savefig(path, dpi=110)
        plt.close("all")
        return path
    except Exception as exc:  # plot only; reason codes use the booster's own TreeSHAP output
        log.warning("SHAP summary plot skipped: %s", exc)
        return None


def _track(cfg: TrainConfig, version: str, metrics: dict[str, Any], out_dir: Path) -> str:
    from ml.tracking import log_run

    t = metrics["test"]
    flat = {
        "cv_mean_pr_auc": metrics["cv"]["mean_pr_auc"],
        "cv_baseline_mean_pr_auc": metrics["cv"]["baseline_mean_pr_auc"],
        "test_pr_auc": t["pr_auc"]["value"],
        "test_pr_auc_ci_low": t["pr_auc"]["ci_low"],
        "test_pr_auc_ci_high": t["pr_auc"]["ci_high"],
        "test_roc_auc": t["roc_auc"]["value"],
        "test_precision_top5": t["top_5pct"]["precision"],
        "test_recall_top5": t["top_5pct"]["recall"],
        "test_precision_top20": t["top_20pct"]["precision"],
        "test_recall_top20": t["top_20pct"]["recall"],
        "test_brier_uncalibrated": t["brier_uncalibrated"],
        "test_brier_calibrated": t["brier_calibrated"],
        "baseline_test_pr_auc": t["baseline"]["pr_auc"]["value"],
        "random_split_pr_auc_mean": metrics["random_split"]["pr_auc_mean"],
    }
    for a in metrics["ablations"]:
        flat[f"ablation_{a['key']}_cv_pr_auc"] = a["cv_pr_auc"]
    params: dict[str, Any] = {
        "setup": metrics["model"]["label"],
        "features": ",".join(metrics["model"]["features"]),
        "optuna_trials": cfg.optuna_trials,
        "seed": cfg.seed,
    }
    for c in metrics["model"]["components"]:
        params.update({f"{c['family']}_{k}": v for k, v in c["params"].items()})
    assert cfg.mlruns_dir is not None
    return log_run(
        cfg.mlruns_dir,
        run_name=version,
        params=params,
        metrics=flat,
        artifact_dirs=[out_dir],
        tags={"version": version, "fast": str(cfg.fast), "protocol": "v2"},
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the fraud triage model")
    parser.add_argument("--data", type=Path, default=None, help="Path to fraud_oracle.csv")
    parser.add_argument("--trials", type=int, default=None, help="Optuna trials per model family")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Quick dry run: few trials, stops before the test period, writes nothing",
    )
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--version", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = TrainConfig()
    if args.fast:
        cfg = cfg.quick()
    cfg = replace(
        cfg,
        data_path=args.data or cfg.data_path,
        optuna_trials=args.trials or cfg.optuna_trials,
        mlruns_dir=None if args.no_mlflow else cfg.mlruns_dir,
        version=args.version or (f"dev-{int(time.time())}" if args.fast else None),
        artifacts_dir=Path(tempfile.mkdtemp(prefix="ml-fast-")) if args.fast else cfg.artifacts_dir,
    )
    try:
        metrics = run(cfg)
    except StopTraining as exc:
        log.error("STOPPED: %s", exc)
        raise SystemExit(2) from exc
    t = metrics["test"]
    summary: dict[str, Any] = {
        "version": metrics["version"],
        "setup": metrics["model"]["label"],
        "cv_mean_pr_auc": metrics["cv"]["mean_pr_auc"],
    }
    if t is not None:
        summary.update(test_pr_auc=t["pr_auc"], test_roc_auc=t["roc_auc"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
