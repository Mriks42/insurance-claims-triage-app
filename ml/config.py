"""Paths, seeds and fixed settings for the training pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "fraud_oracle.csv"
ARTIFACTS_DIR = REPO_ROOT / "ml" / "artifacts"
MODEL_CARD_PATH = REPO_ROOT / "docs" / "MODEL_CARD.md"
MLRUNS_DIR = REPO_ROOT / "mlruns"

LABEL = "FraudFound_P"
SEED = 42
N_THREADS = 4  # fixed so tree building is reproducible


@dataclass(frozen=True)
class TrainConfig:
    data_path: Path = DATA_PATH
    artifacts_dir: Path = ARTIFACTS_DIR
    model_card_path: Path | None = MODEL_CARD_PATH
    mlruns_dir: Path | None = MLRUNS_DIR
    seed: int = SEED
    split_fractions: tuple[float, float] = (0.70, 0.85)  # cumulative train, train+val
    tier_shares: dict[str, float] = field(default_factory=lambda: {"high": 0.05, "medium": 0.15})
    optuna_trials: int = 100
    bootstrap: int = 2000
    random_split_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    min_test_positives: int = 100
    max_ci_half_width: float = 0.06
    age_drop_threshold: float = 0.01  # Q1: drop Age if removing it costs less than this
    min_make_rows: int = 50  # rarer makes are grouped as "Other"
    min_group_size: int = 30  # fairness: smaller groups are "too small to judge"
    min_group_referrals: int = 5
    fast: bool = False  # quick dev run: fewer trials and resamples, nothing written to docs/
    version: str | None = None

    def quick(self) -> TrainConfig:
        from dataclasses import replace

        return replace(self, optuna_trials=8, bootstrap=200, random_split_seeds=(0, 1), fast=True)
