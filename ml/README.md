# ml/: fraud model training

Trains the claim fraud triage model from `data/fraud_oracle.csv` (Kaggle, not committed) and writes a versioned bundle to `ml/artifacts/<version>/`. The scorer service loads that bundle. Results are in [docs/MODEL_CARD.md](../docs/MODEL_CARD.md).

## Run

```bash
brew install libomp     # macOS only: XGBoost and LightGBM need the OpenMP runtime
uv sync
make train              # full run: about 100 Optuna trials per model family
make train-fast         # quick dry run into a temp dir (doesn't touch artifacts or docs)
make model-card         # re-render docs/MODEL_CARD.md from ml/artifacts/LATEST
make test-ml            # tests run on a synthetic dataset, so the CSV isn't needed
```

Browse runs with `uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

## What `python -m ml.train` does

1. **Validate:** Pandera checks on the raw file and the cleaned frame, and a data-issues report. Age 0 means not recorded; the one row without a claim date is dropped.
2. **Split:** the filed date is rebuilt from the calendar fields (`ml/dates.py`). The earliest ~70% of claims by filed date go to train, the next ~15% to validation and the latest ~15% to test, cut on date boundaries. Training stops if the test period has fewer than 100 fraud cases.
3. **Tune:** logistic regression, XGBoost and LightGBM (Optuna), scored on validation PR-AUC only.
4. **Age decision:** Age is dropped if removing it costs less than 0.01 validation PR-AUC, and then everything is re-tuned.
5. **Calibrate:** Platt or isotonic, whichever has the lower cross-fitted Brier score. Tier thresholds (top 5% High, next 15% Medium) and the percentile reference both come from validation.
6. **Ablations** on validation: add the calendar fields, add sex and marital status, toggle Age, add supplements, remove make, remove the claim gap.
7. **Test period, once:** PR-AUC and ROC-AUC with bootstrap CIs, top 5% and 20%, tiers, calibration, the baseline comparison, a random-split comparison and the fairness audit.
8. **Bundle:** written and then reloaded with `model_runtime` (the scorer's code) to confirm it scores identically, logged to MLflow, followed by the model card and the `LATEST` pointer.

## Bundle contents

`manifest.json` (version, git commit, data hash, library versions, SHA-256 per file), the booster in its native format, `preprocessing.json`, `calibration.json`, `thresholds.json`, `percentiles.json`, `reasons.json`, `metrics.json`, `fairness.json`, `split_report.json`, `data_issues.json` and `plots/`. The bundle contains no pickles.
