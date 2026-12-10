"""Leakage audit: how PolicyNumber leaked in the earlier capstone, and whether this model is exposed.

    uv run python -m ml.leakage      # writes ml/leakage_audit.json and docs/LEAKAGE_AUDIT.md

Findings this script reproduces (numbers come from the run, not from this docstring):
- PolicyNumber alone carries no signal, but next to the other columns it lets a model find
  clusters of related claims that sit close together in file order.
- Even without PolicyNumber, the calendar fields identify those clusters, so random splits
  are optimistic when calendar fields are in the model.
- With this model's features, keeping blocks of neighbouring rows together doesn't change the
  score, so the model doesn't exploit the clusters.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from ml.config import DATA_PATH, LABEL, REPO_ROOT, SEED
from ml.data import clean, load_raw
from ml.dates import add_dates
from ml.features import CALENDAR, CANDIDATE_FEATURES
from ml.split import time_split

JSON_PATH = REPO_ROOT / "ml" / "leakage_audit.json"
DOC_PATH = REPO_ROOT / "docs" / "LEAKAGE_AUDIT.md"
SEEDS = range(6)
BLOCKS = (1, 40, 400)


def _frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    x = df[cols].copy()
    for c in cols:
        if not pd.api.types.is_numeric_dtype(x[c]):
            x[c] = x[c].astype("category")
    return x


def _lgbm(seed: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        verbose=-1,
        random_state=seed,
        n_jobs=4,
        deterministic=True,
        force_row_wise=True,
    )


def _blocked_pr_auc(df: pd.DataFrame, cols: list[str], block: int, seed: int) -> float:
    """Hold out ~20% of blocks of `block` consecutive policy numbers (block 1 = plain random)."""
    y = df[LABEL].to_numpy()
    rng = np.random.default_rng(seed)
    blocks = np.arange(len(df)) // block
    test = np.isin(blocks, np.flatnonzero(rng.random(blocks.max() + 1) < 0.2))
    x = _frame(df, cols)
    m = _lgbm(seed).fit(x[~test], y[~test])
    proba = np.asarray(m.predict_proba(x[test]))
    return float(average_precision_score(y[test], proba[:, 1]))


def _summary(vals: list[float]) -> dict[str, float]:
    return {"mean": round(float(np.mean(vals)), 3), "sd": round(float(np.std(vals, ddof=1)), 3)}


def run(data_path: Path = DATA_PATH) -> dict[str, Any]:
    raw = load_raw(data_path)
    df = add_dates(clean(raw)).sort_values("PolicyNumber").reset_index(drop=True)
    y = df[LABEL].to_numpy()
    out: dict[str, Any] = {"rows": len(df), "seeds": len(SEEDS)}

    # 1. PolicyNumber alone: label of the 10 nearest policy numbers in training
    tr, te = train_test_split(df, test_size=0.2, stratify=df[LABEL], random_state=SEED)
    order = np.argsort(tr["PolicyNumber"].to_numpy())
    trp, ty = tr["PolicyNumber"].to_numpy()[order], tr[LABEL].to_numpy()[order]
    idx = np.searchsorted(trp, te["PolicyNumber"].to_numpy())
    near = [ty[max(0, i - 5) : i + 5].mean() for i in idx]
    out["policy_number_only_pr_auc"] = round(float(average_precision_score(te[LABEL], near)), 3)
    out["base_rate"] = round(float(y.mean()), 3)

    # 2. the capstone situation: all raw columns, random split, with and without PolicyNumber
    raw_cols = [c for c in raw.columns if c not in (LABEL, "RepNumber")]
    no_id = [c for c in raw_cols if c != "PolicyNumber"]
    out["all_columns_random_split"] = {
        "without_policy_number": _summary([_blocked_pr_auc(df, no_id, 1, s) for s in SEEDS]),
        "with_policy_number": _summary([_blocked_pr_auc(df, raw_cols, 1, s) for s in SEEDS]),
    }
    x = _frame(df, raw_cols)
    gain = pd.Series(_lgbm(SEED).fit(x, y).booster_.feature_importance("gain"), index=raw_cols)
    out["policy_number_share_of_gain"] = round(float(gain["PolicyNumber"] / gain.sum()), 3)

    # 3. are fraud claims' closest look-alikes nearby in file order?
    feat = [c for c in raw.columns if c not in ("PolicyNumber", "RepNumber", LABEL)]
    a = df[feat].astype(str).to_numpy()
    rng = np.random.default_rng(SEED)
    agree: dict[str, list[tuple[int, int]]] = {"nearby": [], "random": []}
    n = len(df)
    for i in range(n):
        cands = {
            "nearby": np.array([j for j in range(max(0, i - 20), min(n, i + 21)) if j != i]),
            "random": rng.choice(np.delete(np.arange(n), i), 40, replace=False),
        }
        for k, c in cands.items():
            j = c[int(np.argmax((a[c] == a[i]).sum(axis=1)))]
            agree[k].append((int(y[i]), int(y[j])))
    lookalike = {}
    for k, pairs in agree.items():
        p = np.array(pairs)
        lookalike[k] = {
            "fraud_rows": round(float(p[p[:, 0] == 1, 1].mean()), 3),
            "non_fraud_rows": round(float(p[p[:, 0] == 0, 1].mean()), 3),
        }
    out["closest_lookalike_is_fraud"] = lookalike

    # 4. blocked splits: does keeping neighbouring rows together change the score?
    sets = {
        "all raw columns except PolicyNumber and RepNumber": no_id,
        "this model's candidate features": list(CANDIDATE_FEATURES),
        "candidate features + calendar fields": list(CANDIDATE_FEATURES) + list(CALENDAR),
    }
    out["blocked_splits"] = {
        name: {str(b): _summary([_blocked_pr_auc(df, cols, b, s) for s in SEEDS]) for b in BLOCKS}
        for name, cols in sets.items()
    }

    # 5. which accident years sit in each period of the time split
    d2 = add_dates(clean(raw))
    sp = time_split(d2)
    period = pd.Series("train", index=d2.index)
    period.iloc[sp.val] = "validation"
    period.iloc[sp.test] = "test"
    tab = pd.crosstab(d2["Year"], period.to_numpy())
    out["accident_year_by_period"] = {
        str(year): {str(k): int(v) for k, v in row.items()} for year, row in tab.iterrows()
    }
    return out


def render(r: dict[str, Any]) -> str:
    acr = r["all_columns_random_split"]
    la = r["closest_lookalike_is_fraud"]
    b = r["blocked_splits"]
    L = [
        "# Leakage audit",
        "",
        "> Generated by `python -m ml.leakage`. Do not edit by hand.",
        "",
        "The earlier capstone found that `PolicyNumber`, a row ID, inflated test PR-AUC from about 0.20 to 0.79 "
        "and dropped it. This audit checks *how* it leaked and whether this project's model is still exposed. "
        f"All scores are LightGBM PR-AUC, mean ± sd over {r['seeds']} seeds, base rate {r['base_rate']}.",
        "",
        "## 1. PolicyNumber only leaks next to other columns",
        "",
        f"- A model that knows only `PolicyNumber` (fraud rate of the 10 nearest policy numbers) scores "
        f"**{r['policy_number_only_pr_auc']}**, which is chance level.",
        f"- With all raw columns on a random split: **{acr['without_policy_number']['mean']}** without "
        f"`PolicyNumber`, **{acr['with_policy_number']['mean']}** with it, and `PolicyNumber` takes "
        f"{100 * r['policy_number_share_of_gain']:.0f}% of the model's gain.",
        "",
        "## 2. Related claims sit next to each other in the file",
        "",
        "For each claim, take the most similar other claim (most columns equal) and ask whether it is fraud:",
        "",
        "| Where the look-alike comes from | Fraud claims | Non-fraud claims |",
        "|---|---|---|",
        f"| Within ±20 policy numbers | {100 * la['nearby']['fraud_rows']:.1f}% | {100 * la['nearby']['non_fraud_rows']:.1f}% |",
        f"| 40 random claims (control) | {100 * la['random']['fraud_rows']:.1f}% | {100 * la['random']['non_fraud_rows']:.1f}% |",
        "",
        "Fraud claims have related fraud claims close by in file order. There are no exact duplicates; the file "
        "doesn't say whether these are repeat claims, related parties or an artefact of how the data was built. "
        "On a random split one relative lands in training and the other in test, and `PolicyNumber` lets the "
        "trees find the neighbourhood.",
        "",
        "## 3. Is this model exposed?",
        "",
        "Hold out about 20% of *blocks* of consecutive policy numbers instead of single rows. If a model relies on "
        "relatives being in training, its score drops as blocks get bigger.",
        "",
        "| Columns | Single rows (plain random) | Blocks of 40 | Blocks of 400 |",
        "|---|---|---|---|",
    ]
    for name, res in b.items():
        L.append(
            f"| {name} | "
            + " | ".join(f"{res[k]['mean']:.3f} ± {res[k]['sd']:.3f}" for k in ("1", "40", "400"))
            + " |"
        )
    L += [
        "",
        "- **This model's features hold up**: keeping blocks together does not lower the score, so the model is "
        "not exploiting related claims.",
        "- **Calendar fields carry the leak**: adding them lets a model recognise relatives (they share dates), and "
        "the score falls once relatives can't be in training. This is one more reason calendar fields are out of "
        "the model by default, and it explains why adding them hurts on the time folds.",
        "- **Random splits with all columns are optimistic**: the capstone's random-split results included "
        "calendar fields, so part of its score came from relatives in training.",
        "",
        "## 4. The time split",
        "",
        "Policy numbers run in accident-year order, and within a year their order has nothing to do with filing "
        "date. The test period is almost all accident-year 1996, and the development period contains earlier "
        "1996 claims, so relatives can straddle the boundary:",
        "",
        "| Accident year | Train | Validation | Test |",
        "|---|---|---|---|",
    ]
    for year, row in r["accident_year_by_period"].items():
        L.append(
            f"| {year} | {row.get('train', 0):,} | {row.get('validation', 0):,} | {row.get('test', 0):,} |"
        )
    L += [
        "",
        "Because this model's features don't let it recognise relatives (section 3), that doesn't inflate its "
        "test-period score. In production, a relative filed earlier would genuinely be in the history; the "
        "investigation facts panel shows the most similar decided claims for exactly that reason.",
        "",
    ]
    return "\n".join(L)


def main() -> None:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    import sys

    if "--render-only" in sys.argv:  # re-render the doc from the saved results
        r = json.loads(JSON_PATH.read_text())
    else:
        r = run()
        JSON_PATH.write_text(json.dumps(r, indent=2) + "\n")
    DOC_PATH.write_text(render(r))
    print(f"Wrote {JSON_PATH} and {DOC_PATH}")


if __name__ == "__main__":
    main()
