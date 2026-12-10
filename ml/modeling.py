"""Fit and tune the three model families. Tuning uses validation PR-AUC only."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import xgboost as xgb
from model_runtime import Encoder, Standardizer
from model_runtime.models import (
    LightGBMModel,
    LinearLayout,
    LogisticModel,
    MarginModel,
    XGBoostModel,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from ml.config import N_THREADS

optuna.logging.set_verbosity(optuna.logging.WARNING)

# L2 strength (alpha = 1/C in older scikit-learn terms)
LOGISTIC_ALPHA_GRID = [round(float(a), 6) for a in np.logspace(-2, 3, 11)]


@dataclass
class TunedModel:
    family: str  # logistic | xgboost | lightgbm
    params: dict[str, Any]
    val_pr_auc: float
    trials: int


def linear_layout(encoder: Encoder) -> LinearLayout:
    """Indicator per band for ordinal columns, plus an 'is missing' flag where values may be missing."""
    ordinal: dict[int, int] = {}
    missing: list[int] = []
    col = 0
    for f in encoder.features:
        if f.kind == "ordinal":
            ordinal[col] = len(f.order)
        if f.kind == "numeric" and f.allow_missing:
            missing.append(col)
        col += len(f.columns)
    return LinearLayout(
        n_columns=len(encoder.columns), ordinal_levels=ordinal, missing_indicators=tuple(missing)
    )


# --- fitting ---------------------------------------------------------------------------------
def fit_logistic(
    x: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int, layout: LinearLayout
) -> LogisticModel:
    expanded = layout.expand(x)
    std = Standardizer.fit(expanded)
    clf = LogisticRegression(alpha=float(params["alpha"]), max_iter=5000, random_state=seed)
    clf.fit(std.transform(expanded), y)
    return LogisticModel(
        layout, std, clf.coef_.ravel().astype(np.float64), float(clf.intercept_[0])
    )


def _xgb_params(params: dict[str, Any], seed: int) -> tuple[dict[str, Any], int]:
    p = dict(params)
    rounds = int(p.pop("num_boost_round"))
    p.update(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        nthread=N_THREADS,
        seed=seed,
        verbosity=0,
    )
    return p, rounds


def fit_xgboost(
    x: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int, columns: list[str]
) -> XGBoostModel:
    p, rounds = _xgb_params(params, seed)
    dtrain = xgb.DMatrix(x, label=y, feature_names=columns, missing=np.nan)
    booster = xgb.train(p, dtrain, num_boost_round=rounds)
    return XGBoostModel(booster, columns)


def _lgb_params(params: dict[str, Any], seed: int) -> tuple[dict[str, Any], int]:
    p = dict(params)
    rounds = int(p.pop("num_boost_round"))
    p.update(
        objective="binary",
        metric="average_precision",
        deterministic=True,
        force_row_wise=True,
        num_threads=N_THREADS,
        seed=seed,
        bagging_seed=seed,
        feature_fraction_seed=seed,
        data_random_seed=seed,
        bagging_freq=1,
        feature_pre_filter=False,
        verbose=-1,
    )
    return p, rounds


def fit_lightgbm(
    x: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int, columns: list[str]
) -> LightGBMModel:
    p, rounds = _lgb_params(params, seed)
    dtrain = lgb.Dataset(
        x, label=y, feature_name=columns, free_raw_data=False, params={"verbose": -1}
    )
    booster = lgb.train(p, dtrain, num_boost_round=rounds)
    return LightGBMModel(booster)


def fit(
    family: str, x: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int, encoder: Encoder
) -> MarginModel:
    if family == "logistic":
        return fit_logistic(x, y, params, seed, linear_layout(encoder))
    if family == "xgboost":
        return fit_xgboost(x, y, params, seed, encoder.columns)
    if family == "lightgbm":
        return fit_lightgbm(x, y, params, seed, encoder.columns)
    raise ValueError(family)


def model_feature_names(model: MarginModel, columns: list[str]) -> list[str]:
    """Input columns as recorded inside the fitted model object itself."""
    if isinstance(model, XGBoostModel):
        return list(model.booster.feature_names or [])
    if isinstance(model, LightGBMModel):
        return list(model.booster.feature_name())
    return list(columns)  # logistic: coefficients add back up per encoded column


# --- tuning ------------------------------------------------------------------------------------
def _suggest_xgb(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "num_boost_round": trial.suggest_int("num_boost_round", 50, 1000, log=True),
        "eta": trial.suggest_float("eta", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 7),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "lambda": trial.suggest_float("lambda", 1e-3, 30.0, log=True),
        "alpha": trial.suggest_float("alpha", 1e-3, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 16.0, log=True),
    }


def _suggest_lgb(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "num_boost_round": trial.suggest_int("num_boost_round", 50, 1000, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 64, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 5, 200, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
        "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 2.0),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 16.0, log=True),
    }


def tune(
    family: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    encoder: Encoder,
    *,
    trials: int,
    seed: int,
    on_trial: Callable[[str, int, float], None] | None = None,
) -> TunedModel:
    if family == "logistic":
        layout = linear_layout(encoder)
        best: tuple[float, float] | None = None
        for a in LOGISTIC_ALPHA_GRID:
            m = fit_logistic(x_train, y_train, {"alpha": a}, seed, layout)
            score = float(average_precision_score(y_val, m.margin(x_val)))
            if best is None or score > best[1]:
                best = (a, score)
        assert best is not None
        return TunedModel("logistic", {"alpha": best[0]}, best[1], len(LOGISTIC_ALPHA_GRID))

    suggest = _suggest_xgb if family == "xgboost" else _suggest_lgb

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial)
        model = fit(family, x_train, y_train, params, seed, encoder)
        score = float(average_precision_score(y_val, model.margin(x_val)))
        if on_trial:
            on_trial(family, trial.number, score)
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials, n_jobs=1)
    return TunedModel(family, dict(study.best_params), float(study.best_value), trials)
