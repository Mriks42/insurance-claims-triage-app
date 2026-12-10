"""Train the fraud model end to end: `python -m ml.train` (or `make train`).

Order of work, so the test period is used exactly once at the end:
  1. validate data and report issues
  2. rebuild dates, time-based split, stop if the test period has too few frauds
  3. tune logistic / XGBoost / LightGBM on validation PR-AUC
  4. decide on Age (Q1) with a validation ablation; re-tune if the feature set changes
  5. calibrate, set tier thresholds and the percentile reference on validation
  6. feature ablations on validation
  7. test-period evaluation, baseline comparison, random-split comparison, fairness
  8. write the bundle, reload it with the scorer runtime and check it scores identically
  9. MLflow run, docs/MODEL_CARD.md, ml/artifacts/LATEST
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from model_runtime import ScoringModel, Standardizer, load_bundle
from model_runtime.models import MarginModel, sigmoid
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
    NO_SENTENCE,
    NOT_KNOWN_AT_FILING,
    PROTECTED,
    REDUNDANT,
    build_encoder,
    reason_templates,
    to_records,
)
from ml.modeling import TunedModel, fit, model_feature_names, tune
from ml.split import label_drift, split_report, time_split

log = logging.getLogger("ml.train")
FAMILIES = ("logistic", "xgboost", "lightgbm")


class StopTraining(RuntimeError):
    """Raised when a pre-agreed stop condition is hit (e.g. too few test frauds)."""


class Matrices:
    """Encoder fitted on the training split plus the three encoded matrices."""

    def __init__(self, features: list[str], parts: dict[str, pd.DataFrame], min_make_rows: int):
        self.features = features
        self.encoder = build_encoder(features, parts["train"], min_make_rows)
        self.x = {k: self.encoder.transform(to_records(v, features)) for k, v in parts.items()}

    @property
    def columns(self) -> list[str]:
        return self.encoder.columns


def _tune_all(m: Matrices, y: dict[str, np.ndarray], cfg: TrainConfig) -> dict[str, TunedModel]:
    out = {}
    for family in FAMILIES:
        t0 = time.time()
        out[family] = tune(
            family,
            m.x["train"],
            y["train"],
            m.x["val"],
            y["val"],
            m.encoder,
            trials=cfg.optuna_trials,
            seed=cfg.seed,
        )
        log.info(
            "  %-8s val PR-AUC %.4f (%d trials, %.0fs)",
            family,
            out[family].val_pr_auc,
            out[family].trials,
            time.time() - t0,
        )
    return out


def _best(tuned: dict[str, TunedModel]) -> TunedModel:
    return max(tuned.values(), key=lambda t: t.val_pr_auc)


def _fit_and_margin(
    family: str,
    params: dict[str, Any],
    m: Matrices,
    y: dict[str, np.ndarray],
    seed: int,
    parts: tuple[str, ...],
) -> tuple[MarginModel, dict[str, np.ndarray]]:
    model = fit(family, m.x["train"], y["train"], params, seed, m.encoder)
    return model, {p: model.margin(m.x[p]) for p in parts}


def run(cfg: TrainConfig) -> dict[str, Any]:
    started = time.time()
    # ---------------------------------------------------------------- 1. data
    raw = load_raw(cfg.data_path)
    data_sha = file_sha256(cfg.data_path)
    schema_failures = validate_raw(raw)
    issues = data_issues(raw)
    df = add_dates(clean(raw))
    gaps = gap_summary(df)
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
    split_rep["gap_summary"] = gaps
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
            f"Test period has {test_fraud} fraud cases (< {cfg.min_test_positives}); PR-AUC would be unstable. "
            "Proposed alternative: rolling-origin evaluation over several later windows."
        )
    parts = {k: df.iloc[split.indices(k)].reset_index(drop=True) for k in ("train", "val", "test")}
    y = {k: v[LABEL].to_numpy().astype(int) for k, v in parts.items()}

    # ---------------------------------------------------------------- 3. tune on candidates
    candidate = list(CANDIDATE_FEATURES)
    m_cand = Matrices(candidate, parts, cfg.min_make_rows)
    log.info("Tuning on %d candidate features (%d columns)", len(candidate), len(m_cand.columns))
    tuned_cand = _tune_all(m_cand, y, cfg)
    best_cand = _best(tuned_cand)

    # ---------------------------------------------------------------- 4. Age decision (Q1)
    no_age = [f for f in candidate if f != "Age"]
    m_no_age = Matrices(no_age, parts, cfg.min_make_rows)
    _, with_age = _fit_and_margin(best_cand.family, best_cand.params, m_cand, y, cfg.seed, ("val",))
    _, without_age = _fit_and_margin(
        best_cand.family, best_cand.params, m_no_age, y, cfg.seed, ("val",)
    )
    pr_with = ev.pr_auc(y["val"], with_age["val"])
    pr_without = ev.pr_auc(y["val"], without_age["val"])
    drop_age = (pr_without - pr_with) > -cfg.age_drop_threshold
    age_decision = {
        "rule": f"drop Age if removing it costs less than {cfg.age_drop_threshold} validation PR-AUC",
        "model": best_cand.family,
        "val_pr_auc_with_age": round(pr_with, 4),
        "val_pr_auc_without_age": round(pr_without, 4),
        "change_when_removed": round(pr_without - pr_with, 4),
        "decision": "dropped" if drop_age else "kept",
    }
    log.info("Age: with %.4f, without %.4f → %s", pr_with, pr_without, age_decision["decision"])
    if drop_age:
        final_features, m = no_age, m_no_age
        log.info("Re-tuning on the final feature set")
        tuned = _tune_all(m, y, cfg)
    else:
        final_features, m, tuned = candidate, m_cand, tuned_cand
    best = _best(tuned)
    log.info("Selected: %s (val PR-AUC %.4f)", best.family, best.val_pr_auc)

    # ---------------------------------------------------------------- 5. fit, calibrate, tiers
    model, margins = _fit_and_margin(best.family, best.params, m, y, cfg.seed, ("train", "val"))
    baseline, base_margins = _fit_and_margin(
        "logistic", tuned["logistic"].params, m, y, cfg.seed, ("val",)
    )
    calibrator, calib_info = choose_calibrator(margins["val"], y["val"], cfg.seed)
    share_high = cfg.tier_shares["high"]
    share_med = cfg.tier_shares["medium"]
    thresholds: dict[str, Any] = {
        "high": float(np.quantile(margins["val"], 1 - share_high)),
        "medium": float(np.quantile(margins["val"], 1 - share_high - share_med)),
        "basis": "raw model score (log-odds); ranking identical to the calibrated probability",
        "target_shares": {
            "high": share_high,
            "medium": share_med,
            "low": round(1 - share_high - share_med, 4),
        },
    }
    similarity = Standardizer.fit(m.x["train"])
    reasons = reason_templates(m.encoder)
    scoring = ScoringModel(
        version="in-memory",
        encoder=m.encoder,
        model=model,
        calibrator=calibrator,
        thresholds=thresholds,
        reference=margins["val"],
        reasons=ReasonTemplates(reasons),
        similarity=similarity,
    )
    val_tiers = scoring.tier_of(margins["val"])
    validation = {
        "pr_auc": round(ev.pr_auc(y["val"], margins["val"]), 4),
        "roc_auc": round(ev.roc_auc(y["val"], margins["val"]), 4),
        "baseline_pr_auc": round(ev.pr_auc(y["val"], base_margins["val"]), 4),
        "tiers": ev.tier_table(y["val"], val_tiers),
        "calibration": calib_info,
        "tuning": {
            k: {"val_pr_auc": round(v.val_pr_auc, 4), "params": v.params, "trials": v.trials}
            for k, v in tuned.items()
        },
        "tuning_candidate_set": {k: round(v.val_pr_auc, 4) for k, v in tuned_cand.items()},
    }

    # ---------------------------------------------------------------- 6. ablations (validation)
    ablation_defs = {
        "add_calendar": (
            "Add calendar features (accident/claim month, week, weekday)",
            final_features + list(CALENDAR),
        ),
        "add_sex_marital": ("Add Sex and MaritalStatus", final_features + list(PROTECTED)),
        "toggle_age": (
            ("Add Age back" if "Age" not in final_features else "Remove Age"),
            ([*final_features, "Age"])
            if "Age" not in final_features
            else [f for f in final_features if f != "Age"],
        ),
        "add_supplements": (
            "Add NumberOfSuppliments (unknown at filing)",
            final_features + list(NOT_KNOWN_AT_FILING),
        ),
        "remove_make": ("Remove vehicle make", [f for f in final_features if f != "Make"]),
        "remove_claim_gap": (
            "Remove accident-to-claim gap",
            [f for f in final_features if f != "claim_gap_days"],
        ),
    }
    # Each variant is re-tuned with the same budget, so the final set doesn't get an unfair edge
    # from hyperparameters that were chosen for it on this same validation set.
    ablations = []
    for key, (label, feats) in ablation_defs.items():
        ma = Matrices(feats, parts, cfg.min_make_rows)
        _, fixed = _fit_and_margin(best.family, best.params, ma, y, cfg.seed, ("val",))
        retuned = tune(
            best.family,
            ma.x["train"],
            y["train"],
            ma.x["val"],
            y["val"],
            ma.encoder,
            trials=cfg.optuna_trials,
            seed=cfg.seed,
        )
        _, am = _fit_and_margin(best.family, retuned.params, ma, y, cfg.seed, ("val",))
        diff = ev.paired_bootstrap_diff(
            y["val"], am["val"], margins["val"], ev.pr_auc, cfg.bootstrap, cfg.seed
        )
        ablations.append(
            {
                "key": key,
                "label": label,
                "features": len(feats),
                "val_pr_auc": round(ev.pr_auc(y["val"], am["val"]), 4),
                "val_roc_auc": round(ev.roc_auc(y["val"], am["val"]), 4),
                "change_vs_final": diff,
                "fixed_params_val_pr_auc": round(ev.pr_auc(y["val"], fixed["val"]), 4),
            }
        )
        log.info(
            "  ablation %-18s val PR-AUC re-tuned %.4f (Δ %+.4f), final's params %.4f",
            key,
            ablations[-1]["val_pr_auc"],
            diff["diff"],
            ablations[-1]["fixed_params_val_pr_auc"],
        )

    # ---------------------------------------------------------------- 7. test period (once)
    log.info("Evaluating on the test period (first and only time)")
    x_test = m.x["test"]
    yt = y["test"]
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

    # random split with the same features and hyperparameters
    random_runs = []
    for s in cfg.random_split_seeds:
        tr, rest = train_test_split(df, test_size=0.30, stratify=df[LABEL], random_state=s)
        _, te = train_test_split(rest, test_size=0.50, stratify=rest[LABEL], random_state=s)
        rparts = {"train": tr.reset_index(drop=True), "test": te.reset_index(drop=True)}
        mr = Matrices(final_features, rparts, cfg.min_make_rows)
        ry = {k: v[LABEL].to_numpy().astype(int) for k, v in rparts.items()}
        rmodel = fit(best.family, mr.x["train"], ry["train"], best.params, cfg.seed, mr.encoder)
        rm = rmodel.margin(mr.x["test"])
        random_runs.append(
            {
                "seed": s,
                "rows": len(te),
                "fraud": int(ry["test"].sum()),
                "pr_auc": round(ev.pr_auc(ry["test"], rm), 4),
                "roc_auc": round(ev.roc_auc(ry["test"], rm), 4),
            }
        )
    rp = np.array([r["pr_auc"] for r in random_runs])
    random_split: dict[str, Any] = {
        "runs": random_runs,
        "pr_auc_mean": round(float(rp.mean()), 4),
        "pr_auc_sd": round(float(rp.std(ddof=1)) if len(rp) > 1 else 0.0, 4),
        "roc_auc_mean": round(float(np.mean([r["roc_auc"] for r in random_runs])), 4),
        "time_split_pr_auc": pr["value"],
        "gap_pr_auc": round(float(rp.mean()) - pr["value"], 4),
    }
    log.info(
        "  random split PR-AUC %.4f ± %.4f vs time split %.4f",
        random_split["pr_auc_mean"],
        random_split["pr_auc_sd"],
        pr["value"],
    )

    # global importance from the same contributions that drive reason codes
    contrib = scoring.feature_contributions(x_test)
    fairness = fairness_report(
        parts["test"],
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

    examples = _examples(parts["test"], final_features, scoring, test_margin)

    # ---------------------------------------------------------------- 8. bundle
    commit = git_commit()
    version = cfg.version or make_version(commit)
    plots_dir = Path(tempfile.mkdtemp(prefix="ml-plots-"))
    ev.plot_pr_curves(
        {f"Final ({best.family})": (yt, test_margin), "Baseline (logistic)": (yt, test_base)},
        float(yt.mean()),
        plots_dir / "pr_curve_test.png",
    )
    ev.plot_calibration(test_metrics["calibration_bins"], plots_dir / "calibration_test.png")
    plot_files = {
        "pr_curve_test.png": plots_dir / "pr_curve_test.png",
        "calibration_test.png": plots_dir / "calibration_test.png",
    }
    shap_plot = _shap_summary(model, x_test, m.columns, plots_dir / "shap_summary_test.png")
    if shap_plot:
        plot_files["shap_summary_test.png"] = shap_plot

    excluded = {
        "always": list(ALWAYS_EXCLUDED),
        "calendar_default": list(CALENDAR),
        "protected_default": list(PROTECTED),
        "redundant": list(REDUNDANT),
        "not_known_at_filing": list(NOT_KNOWN_AT_FILING),
        "no_plain_sentence": list(NO_SENTENCE),
        "age": [] if "Age" in final_features else ["Age"],
    }
    metrics = {
        "version": version,
        "model": {
            "family": best.family,
            "params": best.params,
            "features": final_features,
            "encoded_columns": m.columns,
            "model_inputs": model_feature_names(model, m.columns),
        },
        "excluded_features": excluded,
        "age_decision": age_decision,
        "validation": validation,
        "thresholds": thresholds,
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
        encoder=m.encoder,
        similarity=similarity,
        calibrator=calibrator,
        thresholds=thresholds,
        reference_margins=margins["val"],
        reasons=reasons,
        json_files={
            "metrics.json": metrics,
            "fairness.json": fairness,
            "split_report.json": split_rep,
            "data_issues.json": {"schema_failures": schema_failures, "issues": issues},
        },
        plot_files=plot_files,
        manifest_extra={
            "git_commit": commit,
            "data_sha256": data_sha,
            "data_rows": len(raw),
            "features": final_features,
            "seed": cfg.seed,
        },
    )

    # reload exactly as the scorer will and confirm identical scoring
    loaded = load_bundle(out_dir)
    for name in ("val", "test"):
        recs = to_records(parts[name], final_features)
        reloaded = loaded.margin(recs)
        if not np.allclose(reloaded, model.margin(m.x[name]), atol=1e-6):
            raise RuntimeError(f"Bundle reload changed {name} scores")
    log.info(
        "Bundle %s written (%.2f MB) and verified by reloading",
        out_dir,
        bundle_size_mb(out_dir),
    )

    # ---------------------------------------------------------------- 9. tracking, card, LATEST
    if cfg.mlruns_dir is not None:
        run_id = _track(cfg, version, best, metrics, out_dir)
        log.info("MLflow run %s", run_id)
    if not cfg.fast:
        (cfg.artifacts_dir / "LATEST").write_text(version + "\n")
        if cfg.model_card_path is not None:
            from ml.report import render_model_card

            cfg.model_card_path.write_text(render_model_card(out_dir))
            log.info("Wrote %s", cfg.model_card_path)
    log.info("Done in %.0fs", time.time() - started)
    return metrics


def _examples(
    test: pd.DataFrame, features: list[str], scoring: ScoringModel, margin: np.ndarray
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
        rec = to_records(test.iloc[[i]], features)[0]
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
        explainer = shap.TreeExplainer(booster)
        values = explainer.shap_values(x)
        if isinstance(values, list):  # older LightGBM output: one array per class
            values = values[-1]
        shap.summary_plot(values, x, feature_names=columns, show=False, max_display=20)
        plt.tight_layout()
        plt.savefig(path, dpi=110)
        plt.close("all")
        return path
    except Exception as exc:  # plot only; the reason codes use the booster's own TreeSHAP output
        log.warning("SHAP summary plot skipped: %s", exc)
        return None


def _track(
    cfg: TrainConfig, version: str, best: TunedModel, metrics: dict[str, Any], out_dir: Path
) -> str:
    from ml.tracking import log_run

    t = metrics["test"]
    flat = {
        "val_pr_auc": metrics["validation"]["pr_auc"],
        "val_roc_auc": metrics["validation"]["roc_auc"],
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
        flat[f"ablation_{a['key']}_val_pr_auc"] = a["val_pr_auc"]
    params = {f"param_{k}": v for k, v in best.params.items()}
    params.update(
        family=best.family,
        features=",".join(metrics["model"]["features"]),
        optuna_trials=cfg.optuna_trials,
        seed=cfg.seed,
    )
    assert cfg.mlruns_dir is not None
    return log_run(
        cfg.mlruns_dir,
        run_name=version,
        params=params,
        metrics=flat,
        artifact_dirs=[out_dir],
        tags={"version": version, "fast": str(cfg.fast)},
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the fraud triage model")
    parser.add_argument("--data", type=Path, default=None, help="Path to fraud_oracle.csv")
    parser.add_argument("--trials", type=int, default=None, help="Optuna trials per model family")
    parser.add_argument(
        "--fast", action="store_true", help="Quick dev run (writes a bundle but not LATEST or docs)"
    )
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--version", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = TrainConfig()
    if args.fast:
        cfg = cfg.quick()
    from dataclasses import replace

    cfg = replace(
        cfg,
        data_path=args.data or cfg.data_path,
        optuna_trials=args.trials or cfg.optuna_trials,
        mlruns_dir=None if args.no_mlflow else cfg.mlruns_dir,
        version=args.version or (f"dev-{int(time.time())}" if args.fast else None),
        # quick runs never touch ml/artifacts/ or docs/
        artifacts_dir=Path(tempfile.mkdtemp(prefix="ml-fast-")) if args.fast else cfg.artifacts_dir,
    )
    try:
        metrics = run(cfg)
    except StopTraining as exc:
        log.error("STOPPED: %s", exc)
        raise SystemExit(2) from exc
    t = metrics["test"]
    print(
        json.dumps(
            {
                "version": metrics["version"],
                "family": metrics["model"]["family"],
                "test_pr_auc": t["pr_auc"],
                "test_roc_auc": t["roc_auc"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
