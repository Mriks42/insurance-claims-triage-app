"""Write a versioned model bundle (JSON + native booster file, no pickles)."""

from __future__ import annotations

import datetime as dt
import json
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from model_runtime import Calibrator, Encoder, Standardizer, sha256_file
from model_runtime.bundle import MODEL_FILES
from model_runtime.models import (
    EnsembleModel,
    LightGBMModel,
    LogisticModel,
    MarginModel,
    XGBoostModel,
)

from ml.config import REPO_ROOT


def git_commit() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--",
                "ml",
                "packages",
                "pyproject.toml",
                "uv.lock",
                ":(exclude)ml/artifacts",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def library_versions() -> dict[str, str]:
    import lightgbm
    import optuna
    import pandas
    import pandera
    import sklearn
    import xgboost

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "pandera": pandera.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "lightgbm": lightgbm.__version__,
        "optuna": optuna.__version__,
    }


def make_version(commit: str, today: dt.date | None = None) -> str:
    today = today or dt.date.today()
    return f"{today:%Y.%m.%d}-{commit}"


def _dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=False, default=_json_default) + "\n")


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (dt.date, dt.datetime)):
        return o.isoformat()
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def _save_model(model: MarginModel, path: Path) -> None:
    if isinstance(model, (XGBoostModel, LightGBMModel)):
        model.booster.save_model(str(path))
    elif isinstance(model, LogisticModel):
        _dump(path, model.to_dict())
    else:
        raise TypeError(type(model))


def write_bundle(
    out_dir: Path,
    *,
    version: str,
    model: MarginModel,
    encoder: Encoder,
    similarity: Standardizer,
    calibrator: Calibrator,
    thresholds: dict[str, Any],
    reference_margins: np.ndarray,
    reasons: dict[str, Any],
    json_files: dict[str, Any],
    plot_files: dict[str, Path],
    manifest_extra: dict[str, Any],
) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "plots").mkdir(parents=True)

    model_type = model.model_type
    if isinstance(model, EnsembleModel):
        components = []
        for i, (family, weight, component) in enumerate(model.components, start=1):
            name = f"component_{i}_{MODEL_FILES[family]}"
            _save_model(component, out_dir / name)
            components.append({"family": family, "weight": weight, "file": name})
        _dump(
            out_dir / "ensemble.json",
            {"combine": "weighted mean of log-odds", "components": components},
        )
    else:
        _save_model(model, out_dir / MODEL_FILES[model_type])

    _dump(out_dir / "preprocessing.json", {**encoder.to_spec(), "similarity": similarity.to_dict()})
    _dump(out_dir / "calibration.json", calibrator.to_dict())
    _dump(out_dir / "thresholds.json", thresholds)
    _dump(
        out_dir / "percentiles.json",
        {
            "reference": "validation period, raw model score",
            "definition": "percentile = share of reference claims with a strictly lower score, capped at 99",
            "reference_margins": [round(float(m), 6) for m in np.sort(reference_margins)],
        },
    )
    _dump(out_dir / "reasons.json", reasons)
    for name, obj in json_files.items():
        _dump(out_dir / name, obj)
    for name, src in plot_files.items():
        shutil.copyfile(src, out_dir / "plots" / name)

    files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    manifest = {
        "version": version,
        "model_type": model_type,
        "created_at": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat(),
        **manifest_extra,
        "libraries": library_versions(),
        "files": {str(p.relative_to(out_dir)): sha256_file(p) for p in files},
    }
    _dump(out_dir / "manifest.json", manifest)
    return out_dir


def bundle_size_mb(path: Path) -> float:
    return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6, 2)
