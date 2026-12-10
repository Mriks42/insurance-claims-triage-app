"""Metrics with bootstrap confidence intervals, top-k precision/recall, tiers and plots."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)

Metric = Callable[[np.ndarray, np.ndarray], float]


def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(average_precision_score(y, s))


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s))


def _resample_indices(n: int, b: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def bootstrap_ci(
    y: np.ndarray, s: np.ndarray, metric: Metric, b: int, seed: int
) -> dict[str, float]:
    idx = _resample_indices(len(y), b, seed)
    vals = np.array([metric(y[i], s[i]) for i in idx if 0 < y[i].sum() < len(i)])
    point = metric(y, s)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"value": round(point, 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}


def paired_bootstrap_diff(
    y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, metric: Metric, b: int, seed: int
) -> dict[str, float]:
    """Difference metric(a) − metric(b) on the same resamples."""
    idx = _resample_indices(len(y), b, seed)
    diffs = np.array(
        [metric(y[i], s_a[i]) - metric(y[i], s_b[i]) for i in idx if 0 < y[i].sum() < len(i)]
    )
    point = metric(y, s_a) - metric(y, s_b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff": round(point, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "share_a_better": round(float((diffs > 0).mean()), 3),
    }


def paired_cv_diff(
    ys: list[np.ndarray],
    a: list[np.ndarray],
    b: list[np.ndarray],
    boot: int,
    seed: int,
) -> dict[str, float]:
    """Mean-over-folds PR-AUC of a minus b, resampling claims within each fold on the same draws."""
    rng = np.random.default_rng(seed)

    def mean_diff(idx: list[np.ndarray] | None) -> float:
        vals = []
        for k, (y, sa, sb) in enumerate(zip(ys, a, b, strict=True)):
            i = idx[k] if idx is not None else np.arange(len(y))
            vals.append(pr_auc(y[i], sa[i]) - pr_auc(y[i], sb[i]))
        return float(np.mean(vals))

    diffs = []
    for _ in range(boot):
        idx = [rng.integers(0, len(y), len(y)) for y in ys]
        if all(0 < y[i].sum() < len(i) for y, i in zip(ys, idx, strict=True)):
            diffs.append(mean_diff(idx))
    arr = np.asarray(diffs)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {
        "diff": round(mean_diff(None), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "share_a_better": round(float((arr > 0).mean()), 3),
    }


def top_share(y: np.ndarray, s: np.ndarray, share: float) -> dict[str, float]:
    """Precision and recall when the top ``share`` of claims by score are flagged."""
    k = max(1, math.ceil(share * len(y)))
    order = np.argsort(-s, kind="stable")[:k]
    hits = int(y[order].sum())
    return {
        "share": share,
        "k": k,
        "frauds_caught": hits,
        "precision": round(hits / k, 4),
        "recall": round(hits / max(1, int(y.sum())), 4),
    }


def flagged_metrics(y: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    k = int(flagged.sum())
    hits = int(y[flagged].sum())
    return {
        "flagged": k,
        "flagged_share": round(k / len(y), 4),
        "frauds_caught": hits,
        "precision": round(hits / k, 4) if k else 0.0,
        "recall": round(hits / max(1, int(y.sum())), 4),
    }


def tier_table(y: np.ndarray, tiers: Sequence[str]) -> list[dict[str, Any]]:
    t = np.asarray(tiers)
    base = float(y.mean())
    out = []
    for name in ("high", "medium", "low"):
        mask = t == name
        n = int(mask.sum())
        fraud = int(y[mask].sum())
        rate = fraud / n if n else 0.0
        out.append(
            {
                "tier": name,
                "claims": n,
                "share": round(n / len(y), 4),
                "fraud": fraud,
                "fraud_rate": round(rate, 4),
                "lift": round(rate / base, 2) if base else None,
                "share_of_all_fraud": round(fraud / max(1, int(y.sum())), 4),
            }
        )
    return out


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    order = np.argsort(p, kind="stable")
    out = []
    for chunk in np.array_split(order, n_bins):
        out.append(
            {
                "mean_predicted": round(float(p[chunk].mean()), 4),
                "observed_rate": round(float(y[chunk].mean()), 4),
                "claims": len(chunk),
            }
        )
    return out


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return round(float(brier_score_loss(y, p)), 5)


# --- plots ---------------------------------------------------------------------------------------
def plot_pr_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]], base_rate: float, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for label, (y, s) in curves.items():
        precision, recall, _ = precision_recall_curve(y, s)
        ax.plot(recall, precision, label=f"{label} (PR-AUC {pr_auc(y, s):.3f})")
    ax.axhline(base_rate, color="grey", linestyle=":", label=f"Base rate {base_rate:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall, test period")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_calibration(bins: dict[str, list[dict[str, float]]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    top = 0.0
    for label, rows in bins.items():
        xs = [r["mean_predicted"] for r in rows]
        ys = [r["observed_rate"] for r in rows]
        top = max(top, *xs, *ys)
        ax.plot(xs, ys, marker="o", label=label)
    top = min(1.0, top * 1.1 + 0.01)
    ax.plot([0, top], [0, top], color="grey", linestyle=":", label="Perfect calibration")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("Mean predicted probability (decile)")
    ax.set_ylabel("Observed fraud rate")
    ax.set_title("Calibration, test period")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
