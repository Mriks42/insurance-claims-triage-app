"""Disparate impact of SIU referral across age band, sex and marital status (test period).

Referral is an adverse outcome for the customer, so for every pair of judgeable groups
we compare the lower referral rate to the higher one; a ratio under 0.8 fails the
80% rule. Each group is also compared with the largest group (the reference).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.config import LABEL

AGE_BANDS = [
    (16, 25, "16–25"),
    (26, 35, "26–35"),
    (36, 50, "36–50"),
    (51, 65, "51–65"),
    (66, 200, "Over 65"),
]


def age_band(age: float | None) -> str:
    if age is None or (isinstance(age, float) and np.isnan(age)):
        return "Not recorded"
    for lo, hi, label in AGE_BANDS:
        if lo <= age <= hi:
            return label
    return "Not recorded"


def _group_table(
    groups: pd.Series, y: np.ndarray, flagged: np.ndarray, min_size: int, min_refs: int
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name in sorted(groups.unique(), key=str):
        mask = (groups == name).to_numpy()
        n = int(mask.sum())
        refs = int(flagged[mask].sum())
        legit = mask & (y == 0)
        rows.append(
            {
                "group": str(name),
                "claims": n,
                "referred": refs,
                "referral_rate": round(refs / n, 4) if n else 0.0,
                "fraud_rate": round(float(y[mask].mean()), 4) if n else 0.0,
                "false_positive_rate": round(float(flagged[legit].mean()), 4)
                if legit.any()
                else 0.0,
                "judgeable": n >= min_size and refs >= min_refs,
            }
        )
    judge = [r for r in rows if r["judgeable"]]
    reference = max(rows, key=lambda r: r["claims"])
    for r in rows:
        r["ratio_to_reference"] = (
            round(
                min(r["referral_rate"], reference["referral_rate"])
                / max(r["referral_rate"], reference["referral_rate"]),
                3,
            )
            if r["judgeable"]
            and reference["judgeable"]
            and max(r["referral_rate"], reference["referral_rate"]) > 0
            else None
        )
    rates = [r["referral_rate"] for r in judge]
    worst = round(min(rates) / max(rates), 3) if len(rates) >= 2 and max(rates) > 0 else None
    return {
        "reference_group": reference["group"],
        "groups": rows,
        "min_max_ratio": worst,
        "passes_80_rule": None if worst is None else worst >= 0.8,
        "too_small": [r["group"] for r in rows if not r["judgeable"]],
    }


def _ratio_ci(
    groups: pd.Series, flagged: np.ndarray, judged: list[str], b: int, seed: int
) -> tuple[float, float] | None:
    """Bootstrap 95% interval for lowest/highest referral rate among the judged groups."""
    if len(judged) < 2:
        return None
    g = groups.to_numpy()
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(b):
        idx = rng.integers(0, len(g), len(g))
        gs, fs = g[idx], flagged[idx]
        rates = [fs[gs == name].mean() for name in judged if (gs == name).any()]
        if len(rates) == len(judged) and max(rates) > 0:
            ratios.append(min(rates) / max(rates))
    if not ratios:
        return None
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)


def _gap_drivers(
    groups: pd.Series, table: dict[str, Any], contributions: dict[str, np.ndarray], top: int = 4
) -> list[dict[str, Any]]:
    """Features whose average contribution differs most between the most- and least-referred groups."""
    judged = [r for r in table["groups"] if r["judgeable"]]
    if len(judged) < 2:
        return []
    most = max(judged, key=lambda r: r["referral_rate"])["group"]
    least = min(judged, key=lambda r: r["referral_rate"])["group"]
    g = groups.to_numpy()
    rows = []
    for feature, values in contributions.items():
        a = float(values[g == most].mean())
        b = float(values[g == least].mean())
        rows.append(
            {
                "feature": feature,
                "more_referred_group": most,
                "less_referred_group": least,
                "mean_contribution_more_referred": round(a, 4),
                "mean_contribution_less_referred": round(b, 4),
                "gap": round(a - b, 4),
            }
        )
    rows.sort(key=lambda r: -r["gap"])
    return [r for r in rows[:top] if r["gap"] > 0]


def fairness_report(
    test: pd.DataFrame,
    tiers: list[str],
    *,
    min_size: int,
    min_refs: int,
    contributions: dict[str, np.ndarray] | None = None,
    bootstrap: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    y = test[LABEL].to_numpy()
    t = np.asarray(tiers)
    attrs = {
        "age_band": test["Age"].map(age_band),
        "sex": test["Sex"].astype(str),
        "marital_status": test["MaritalStatus"].astype(str),
    }
    out: dict[str, Any] = {}
    for outcome, flagged in (("siu_referral", t == "high"), ("siu_or_manual_review", t != "low")):
        out[outcome] = {}
        for attr, groups in attrs.items():
            table = _group_table(groups, y, flagged, min_size, min_refs)
            judged = [r["group"] for r in table["groups"] if r["judgeable"]]
            ci = _ratio_ci(groups, flagged, judged, bootstrap, seed) if bootstrap else None
            table["min_max_ratio_ci"] = list(ci) if ci else None
            if contributions is not None:
                table["gap_drivers"] = _gap_drivers(groups, table, contributions)
            out[outcome][attr] = table
    # proxy check: share of Utility vehicles and their referral rate by sex
    util = (test["VehicleCategory"] == "Utility").to_numpy()
    out["proxy_check"] = {
        "utility_vehicle_share_by_sex": {
            s: round(float(util[(test["Sex"] == s).to_numpy()].mean()), 4)
            for s in ("Female", "Male")
        },
        "utility_referral_rate": round(float((t[util] == "high").mean()), 4)
        if util.any()
        else None,
        "non_utility_referral_rate": round(float((t[~util] == "high").mean()), 4),
    }
    return out
