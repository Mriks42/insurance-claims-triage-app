"""Paths, seeds and fixed settings for the training pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "fraud_oracle.csv"
ARTIFACTS_DIR = REPO_ROOT / "ml" / "artifacts"
MODEL_CARD_PATH = REPO_ROOT / "docs" / "MODEL_CARD.md"
MLRUNS_DIR = REPO_ROOT / "mlruns"
# every evaluation on the sealed test period is appended here (committed), so looks are on record
TEST_LOG_PATH = REPO_ROOT / "ml" / "test_evaluations.json"

LABEL = "FraudFound_P"
SEED = 42
N_THREADS = 4  # fixed so tree building is reproducible


@dataclass(frozen=True)
class TrainConfig:
    data_path: Path = DATA_PATH
    artifacts_dir: Path = ARTIFACTS_DIR
    model_card_path: Path | None = MODEL_CARD_PATH
    mlruns_dir: Path | None = MLRUNS_DIR
    test_log_path: Path | None = TEST_LOG_PATH
    seed: int = SEED
    split_fractions: tuple[float, float] = (0.70, 0.85)  # cumulative train, train+val
    tier_shares: dict[str, float] = field(default_factory=lambda: {"high": 0.05, "medium": 0.15})
    optuna_trials: int = 100
    bootstrap: int = 2000
    random_split_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    cv_chunks: int = 8  # development period cut into 8 date-aligned chunks...
    cv_folds: int = 4  # ...validating on each of the last 4 with everything before it
    min_test_positives: int = 100
    max_ci_half_width: float = 0.06
    age_drop_threshold: float = 0.01  # Q1: drop Age if removing it costs less than this (CV PR-AUC)
    min_make_rows: int = 50  # rarer makes are grouped as "Other"
    min_group_size: int = 30  # fairness: smaller groups are "too small to judge"
    min_group_referrals: int = 5
    fast: bool = False  # quick dev run: fewer trials and resamples, nothing written to docs/
    # False stops before the test period is touched: dry runs on the real data must never peek at it
    evaluate_test: bool = True
    version: str | None = None

    def quick(self) -> TrainConfig:
        from dataclasses import replace

        return replace(
            self,
            optuna_trials=8,
            bootstrap=200,
            random_split_seeds=(0, 1),
            fast=True,
            test_log_path=None,
            evaluate_test=False,
        )
