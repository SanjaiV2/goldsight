"""Baselines à battre (CLAUDE.md §5.1). Un modèle qui ne les bat pas n'a aucune valeur.

Toutes suivent l'interface fit(X, y) / predict(X) (codes -1, 0, 1) ; celles qui ont un sens
probabiliste exposent aussi predict_proba (colonnes dans l'ordre -1, 0, 1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from goldsight.models.evaluation import CLASSES


class RandomBaseline:
    """(a) Hasard : hausse ou baisse à pile ou face (jamais neutre)."""

    name = "hasard"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RandomBaseline:  # noqa: N803
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        rng = np.random.default_rng(self.seed)
        return rng.choice(np.array([-1, 1]), size=len(X))


class MajorityBaseline:
    """(b) Classe majoritaire du train (« toujours hausse » sur le gold).

    Ses probabilités = fréquences des classes du train (« climatologie ») : c'est la
    référence probabiliste pour le log-loss et le Brier.
    """

    name = "majoritaire"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> MajorityBaseline:  # noqa: N803
        counts = pd.Series(np.asarray(y)).value_counts().reindex(CLASSES, fill_value=0)
        self.frequencies_ = (counts / counts.sum()).to_numpy(dtype=float)
        self.majority_ = int(counts.idxmax())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return np.full(len(X), self.majority_, dtype=int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return np.tile(self.frequencies_, (len(X), 1))


class TrendBaseline:
    """(c) Suivi de tendance : close au-dessus de la MM200 → hausse, sinon baisse."""

    name = "tendance_mm200"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> TrendBaseline:  # noqa: N803
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return np.where(X["dist_sma_200"].to_numpy() > 0, 1, -1)


BASELINES = (RandomBaseline, MajorityBaseline, TrendBaseline)
