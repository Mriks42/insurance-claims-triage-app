# ml/: fraud model training

Trains the claim fraud triage model from `data/fraud_oracle.csv` (Kaggle, not committed) and writes a versioned bundle to `ml/artifacts/<version>/`. The scorer service loads that bundle. Results are in [docs/MODEL_CARD.md](../docs/MODEL_CARD.md).

## Run

```bash
brew install libomp     # macOS only: XGBoost and LightGBM need the OpenMP runtime
uv sync
make train              # full run: 100 Optuna trials per model family, about 30–40 minutes
make train-fast         # dry run: few trials, stops before the test period, writes nothing
make model-card         # re-render docs/MODEL_CARD.md from ml/artifacts/LATEST
make test-ml            # tests run on a synthetic dataset, so the CSV isn't needed
```

Browse runs with `uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

## What `python -m ml.train` does (protocol v2)

1. **Validate:** Pandera checks on the raw file and the cleaned frame, and a data-issues report. Age 0 means not recorded; the one row without a claim date is dropped.
2. **Periods:** the filed date is rebuilt from the calendar fields (`ml/dates.py`). The earliest ~70% of claims by filed date are train, the next ~15% validation and the latest ~15% test, cut on date boundaries. Train and validation together form the *development period*. The test period stays sealed until step 8, and training stops if it has fewer than 100 fraud cases.
3. **Time folds:** the development period is cut into 8 date-aligned chunks. Each of the last 4 is predicted by a model trained on everything before it.
4. **Tune:** logistic regression, XGBoost and LightGBM (Optuna), scored on the mean PR-AUC across the 4 folds. Age is not a model input (fairness decision; it is used only for the fairness audit). Between the two tree families, a clear winner wins; if they're within noise, XGBoost is used.
5. **Try three changes in order:** a constrained search space, the guideline flags, and an XGBoost + LightGBM average. Each is adopted only if its paired 95% interval is above zero.
6. **Calibrate and set tiers:** calibration (Platt or isotonic), tier thresholds (top 5% High, next 15% Medium) and the percentile reference all come from the pooled out-of-fold scores.
7. **Ablations:** each variant is re-tuned on the same folds with the same budget.
8. **Test period:** the chosen setup is refit on the whole development period and evaluated on the test period. The evaluation is appended to `ml/test_evaluations.json`, so every look at the test period is on record.
9. **Write up:** random-split comparison, fairness audit, and the bundle, which is reloaded with `model_runtime` (the scorer's code) to confirm it scores identically. Then MLflow, the model card and the `LATEST` pointer.

`make train-fast` is a dry run: it stops before step 8 and writes nothing.

## Bundle contents

`manifest.json` (version, git commit, data hash, library versions, SHA-256 per file), the booster in its native format, `preprocessing.json`, `calibration.json`, `thresholds.json`, `percentiles.json`, `reasons.json`, `metrics.json`, `fairness.json`, `split_report.json`, `data_issues.json` and `plots/`. The bundle contains no pickles.
