"""Suivi des expériences avec MLflow : chaque essai (baseline, config, pli, évaluation
finale) devient un « run » avec ses paramètres, ses scores et ses fichiers.

Par défaut : base SQLite locale `mlflow.db` à la racine du dépôt (git-ignorée), consultable
avec `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`. Surcharger avec la variable
d'environnement MLFLOW_TRACKING_URI (ex. le PostgreSQL du docker-compose).
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow

from goldsight.config import PROJECT_ROOT

EXPERIMENT = "goldsight-phase2"


def setup(tracking_uri: str | None = None, experiment: str = EXPERIMENT) -> str:
    uri = tracking_uri or os.environ.get(
        "MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
    )
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    return uri


def _clean(metrics: Mapping[str, float]) -> dict[str, float]:
    return {k: float(v) for k, v in metrics.items() if v == v}  # écarte les NaN


def log_run(
    run_name: str,
    params: Mapping[str, Any],
    metrics: Mapping[str, float],
    tags: Mapping[str, str],
    fold_metrics: list[Mapping[str, float]] | None = None,
    dicts: Mapping[str, Any] | None = None,
    model: Any = None,
) -> str:
    """Enregistre un essai. `fold_metrics[i]` est journalisé avec step = i + 1."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(dict(tags))
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics(_clean(metrics))
        for step, fm in enumerate(fold_metrics or [], start=1):
            mlflow.log_metrics({f"fold_{k}": v for k, v in _clean(fm).items()}, step=step)
        for name, obj in (dicts or {}).items():
            mlflow.log_dict(obj, name)
        if model is not None:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.joblib"
                joblib.dump(model, path)
                mlflow.log_artifact(str(path))
        return str(run.info.run_id)
