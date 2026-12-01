"""Modèles candidats et leurs grilles de réglages, DÉCLARÉES À L'AVANCE.

Les grilles sont volontairement petites : chaque configuration testée est une occasion de
« trouver » un résultat par chance. La sélection se fait uniquement par validation
glissante dans le train ; le dev-test n'évalue que la configuration retenue.

Toute la préparation (standardisation, one-hot) vit dans un Pipeline scikit-learn : elle est
donc apprise sur la partie entraînement de chaque pli, jamais sur la partie évaluée.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ("hour_utc", "day_of_week")
SEED = 42


def make_logistic(feature_columns: Sequence[str], C: float) -> Pipeline:  # noqa: N803
    """Régression logistique multinomiale (référence linéaire)."""
    numeric = [c for c in feature_columns if c not in CATEGORICAL]
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL)),
        ]
    )
    return Pipeline([("prep", prep), ("clf", LogisticRegression(C=C, max_iter=3000))])


def make_lightgbm(feature_columns: Sequence[str], **params: Any) -> LGBMClassifier:
    """Gradient boosting régularisé (signal attendu faible → arbres prudents)."""
    base = {
        "objective": "multiclass",
        "learning_rate": 0.02,
        "min_child_samples": 200,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": SEED,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 4,
        "verbose": -1,
    }
    return LGBMClassifier(**{**base, **params})


ModelFactory = Callable[[Sequence[str]], Any]

# Grilles déclarées avant de voir le moindre résultat.
LOGISTIC_GRID: list[dict[str, Any]] = [{"C": c} for c in (0.001, 0.01, 0.1, 1.0)]
LIGHTGBM_GRID: list[dict[str, Any]] = [
    {"num_leaves": nl, "n_estimators": ne} for nl in (7, 31) for ne in (150, 500)
]

MODEL_FAMILIES: dict[str, tuple[Callable[..., Any], list[dict[str, Any]]]] = {
    "logistique": (make_logistic, LOGISTIC_GRID),
    "lightgbm": (make_lightgbm, LIGHTGBM_GRID),
}
