"""MLflow tracking in a local store under mlruns/ (git-ignored).

MLflow 3.x no longer accepts the plain file store by default, so runs go to a SQLite
file inside mlruns/ with artifacts alongside it. Browse with:
    uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

EXPERIMENT = "fraud-triage"


def log_run(
    mlruns_dir: Path,
    *,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    artifact_dirs: list[Path],
    tags: dict[str, str],
) -> str:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{mlruns_dir / 'mlflow.db'}")
    exp = mlflow.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        exp_id = mlflow.create_experiment(
            EXPERIMENT, artifact_location=(mlruns_dir / "artifacts").as_uri()
        )
    else:
        exp_id = exp.experiment_id
    with mlflow.start_run(experiment_id=exp_id, run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        for d in artifact_dirs:
            mlflow.log_artifacts(str(d), artifact_path=d.name)
        return str(run.info.run_id)
