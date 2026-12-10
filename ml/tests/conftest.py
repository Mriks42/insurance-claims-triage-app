from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from ml.config import TrainConfig
from ml.data import clean, load_raw
from ml.dates import add_dates
from ml.tests.synthetic import write_synthetic_csv


def tiny_config(tmp: Path, csv: Path, version: str = "test") -> TrainConfig:
    return replace(
        TrainConfig(),
        data_path=csv,
        artifacts_dir=tmp / "artifacts",
        model_card_path=None,
        mlruns_dir=None,
        test_log_path=None,
        optuna_trials=3,
        bootstrap=50,
        random_split_seeds=(0,),
        min_test_positives=10,
        min_make_rows=20,
        fast=True,
        version=version,
    )


@pytest.fixture(scope="session")
def synthetic_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_synthetic_csv(tmp_path_factory.mktemp("data") / "synthetic.csv")


@pytest.fixture(scope="session")
def dated(synthetic_csv: Path) -> pd.DataFrame:
    return add_dates(clean(load_raw(synthetic_csv)))


@pytest.fixture(scope="session")
def trained(tmp_path_factory: pytest.TempPathFactory, synthetic_csv: Path) -> dict[str, Any]:
    from ml.train import run

    tmp = tmp_path_factory.mktemp("run")
    cfg = tiny_config(tmp, synthetic_csv)
    metrics = run(cfg)
    return {"metrics": metrics, "bundle": cfg.artifacts_dir / "test", "cfg": cfg}
