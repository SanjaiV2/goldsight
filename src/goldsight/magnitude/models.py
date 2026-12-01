"""Modèles du pivot « ampleur » et leurs petites grilles, DÉCLARÉES À L'AVANCE.

- Régression logistique (référence) : les mesures de volatilité, très asymétriques, passent
  par un log avant la standardisation ; l'heure et le jour sont encodés en one-hot. Toute
  la préparation est apprise sur le train de chaque pli (Pipeline scikit-learn).
- LightGBM binaire, régularisé comme en phase 2.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from goldsight.models.estimators import CATEGORICAL, make_lightgbm

LOG_PREFIXES = ("atr_", "vol_", "rv_", "abs_logret_", "parkinson_", "seas_", "range_pct")
EPS = 1e-8


def is_log_feature(name: str) -> bool:
    return name.startswith(LOG_PREFIXES) and "ratio" not in name


def _safe_log(x: np.ndarray) -> np.ndarray:
    return np.log(np.clip(np.asarray(x, dtype=float), EPS, None))


class BinaryModel:
    """Adapte un classifieur scikit-learn à l'interface predict_proba_notable."""

    def __init__(self, name: str, estimator: Any, features: Sequence[str]) -> None:
        self.name = name
        self.estimator = estimator
        self.features = list(features)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> BinaryModel:  # noqa: N803
        self.estimator.fit(X[self.features], y)
        return self

    def predict_proba_notable(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return np.asarray(self.estimator.predict_proba(X[self.features]))[:, 1]


def make_logistic_binary(features: Sequence[str], C: float) -> BinaryModel:  # noqa: N803
    logs = [f for f in features if is_log_feature(f)]
    cats = [f for f in features if f in CATEGORICAL]
    rest = [f for f in features if f not in logs and f not in cats]
    prep = ColumnTransformer(
        [
            (
                "log",
                Pipeline([("log", FunctionTransformer(_safe_log)), ("sc", StandardScaler())]),
                logs,
            ),
            ("num", StandardScaler(), rest),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
        ]
    )
    est = Pipeline([("prep", prep), ("clf", LogisticRegression(C=C, max_iter=3000))])
    return BinaryModel(f"logistique C={C}", est, features)


def make_lightgbm_binary(features: Sequence[str], **params: Any) -> BinaryModel:
    est = make_lightgbm(features, objective="binary", **params)
    return BinaryModel(f"lightgbm {params}", est, features)


LOGISTIC_GRID: list[dict[str, Any]] = [{"C": c} for c in (0.01, 0.1, 1.0)]
LIGHTGBM_GRID: list[dict[str, Any]] = [
    {"num_leaves": nl, "n_estimators": ne} for nl in (7, 31) for ne in (150, 500)
]
MODEL_FAMILIES = {
    "logistique": (make_logistic_binary, LOGISTIC_GRID),
    "lightgbm": (make_lightgbm_binary, LIGHTGBM_GRID),
}


def make_lightgbm_regressor(**params: Any) -> Any:
    """Variante (b) : régression de log(ampleur), mêmes réglages prudents que le classifieur."""
    from lightgbm import LGBMRegressor

    base = make_lightgbm([], **params).get_params()
    base.update({"objective": "regression"})
    base.pop("class_weight", None)
    return LGBMRegressor(**base)
