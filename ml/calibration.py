"""Calibrate raw log-odds into probabilities, choosing Platt or isotonic by cross-fitted Brier."""

from __future__ import annotations

from typing import Any

import numpy as np
from model_runtime import Calibrator
from model_runtime.models import sigmoid
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold


def fit_platt(margin: np.ndarray, y: np.ndarray) -> Calibrator:
    """Two-parameter logistic fit p = σ(a·margin + b) by maximum likelihood."""

    def nll(theta: np.ndarray) -> float:
        z = theta[0] * margin + theta[1]
        return float(np.sum(np.logaddexp(0.0, z) - y * z))

    def grad(theta: np.ndarray) -> np.ndarray:
        p = sigmoid(theta[0] * margin + theta[1])
        return np.array([np.sum((p - y) * margin), np.sum(p - y)])

    res = minimize(nll, x0=np.array([1.0, 0.0]), jac=grad, method="BFGS")
    return Calibrator(method="platt", a=float(res.x[0]), b=float(res.x[1]))


def fit_isotonic(margin: np.ndarray, y: np.ndarray) -> Calibrator:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(margin, y)
    return Calibrator(
        method="isotonic",
        x=tuple(float(v) for v in iso.X_thresholds_),
        y=tuple(float(v) for v in iso.y_thresholds_),
    )


FITTERS = {"platt": fit_platt, "isotonic": fit_isotonic}


def choose_calibrator(
    margin: np.ndarray, y: np.ndarray, seed: int, folds: int = 5
) -> tuple[Calibrator, dict[str, Any]]:
    """Pick the method with the lower cross-fitted Brier on validation, then fit it on all of it."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    cv: dict[str, float] = {}
    for name, fitter in FITTERS.items():
        preds = np.zeros_like(margin)
        for tr, te in skf.split(margin.reshape(-1, 1), y):
            preds[te] = fitter(margin[tr], y[tr])(margin[te])
        cv[name] = float(brier_score_loss(y, preds))
    method = min(cv, key=lambda k: cv[k])
    calibrator = FITTERS[method](margin, y)
    info = {
        "method": method,
        "cv_brier": cv,
        "val_brier_uncalibrated": float(brier_score_loss(y, sigmoid(margin))),
        "val_brier_calibrated_in_sample": float(brier_score_loss(y, calibrator(margin))),
    }
    return calibrator, info
