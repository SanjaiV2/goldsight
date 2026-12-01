"""Baselines du pivot « ampleur ». Interface : fit(X, y) / predict_proba_notable(X).

La baseline clé est la **persistance** : « la volatilité des 4 prochaines heures ressemblera
à la volatilité récente ». On la rend aussi forte que possible (donc la plus dure à battre) :
une régression logistique à UNE variable, log(volatilité récente), apprise sur le train. Elle
ne fait que traduire la volatilité récente en probabilité ; elle ne voit rien d'autre.

Plusieurs mesures de volatilité récente sont déclarées à l'avance (`PERSISTENCE_FEATURES`) ;
la meilleure en validation glissante dans le train devient LA baseline persistance.

On déclare aussi « persistance + heure » : la volatilité du gold dépend fortement de l'heure
(ouverture de Londres, de New York). Un modèle qui ne bat que la persistance seule a peut-être
juste appris l'horaire ; battre « persistance + heure » montre un apport au-delà des deux
effets évidents.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

# Mesures de volatilité récente candidates (toutes calculées sur des bougies ≤ T).
PERSISTENCE_FEATURES: tuple[str, ...] = ("abs_logret_4", "rv_12", "vol_24", "atr_14_pct")
EPS = 1e-8


def _log(x: pd.Series) -> np.ndarray:
    return np.log(x.to_numpy(dtype=float).clip(min=EPS)).reshape(-1, 1)


class MajorityBaseline:
    """Probabilité constante = fréquence de « notable » dans le train."""

    name = "majoritaire"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> MajorityBaseline:  # noqa: N803
        self.p_ = float(np.mean(y))
        return self

    def predict_proba_notable(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return np.full(len(X), self.p_)


class PersistenceBaseline:
    """Volatilité future = volatilité récente (logistique sur log(feature))."""

    def __init__(self, feature: str) -> None:
        self.feature = feature
        self.name = f"persistance_{feature}"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> PersistenceBaseline:  # noqa: N803
        self.clf_ = LogisticRegression(C=1e6, max_iter=1000).fit(_log(X[self.feature]), y)
        return self

    def predict_proba_notable(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return self.clf_.predict_proba(_log(X[self.feature]))[:, 1]


class HourSeasonalityBaseline:
    """Fréquence de « notable » selon l'heure UTC dans le train (lissage de Laplace)."""

    name = "saisonnalite_heure"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> HourSeasonalityBaseline:  # noqa: N803
        frame = pd.DataFrame({"h": X["hour_utc"].to_numpy(), "y": np.asarray(y)})
        stats = frame.groupby("h")["y"].agg(["sum", "count"])
        self.prior_ = float(np.mean(y))
        self.table_ = ((stats["sum"] + self.prior_) / (stats["count"] + 1)).to_dict()
        return self

    def predict_proba_notable(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return np.array([self.table_.get(h, self.prior_) for h in X["hour_utc"].to_numpy()])


class PersistencePlusHourBaseline:
    """Persistance + heure UTC (one-hot) : les deux effets « évidents » réunis."""

    def __init__(self, feature: str) -> None:
        self.feature = feature
        self.name = f"persistance_{feature}+heure"

    def _design(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        hours = self.enc_.transform(X[["hour_utc"]].to_numpy())
        return np.hstack([_log(X[self.feature]), hours])

    def fit(self, X: pd.DataFrame, y: pd.Series) -> PersistencePlusHourBaseline:  # noqa: N803
        self.enc_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.enc_.fit(X[["hour_utc"]].to_numpy())
        self.clf_ = LogisticRegression(C=1.0, max_iter=2000).fit(self._design(X), y)
        return self

    def predict_proba_notable(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return self.clf_.predict_proba(self._design(X))[:, 1]
