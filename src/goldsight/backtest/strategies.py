"""Règles directionnelles simples, DÉCLARÉES À L'AVANCE (on ne connaît pas la direction :
ces règles servent de support pour tester si la prévision d'ampleur aide à trader).

Chacune n'utilise que des features ≤ T. Renvoie -1 (vendre), +1 (acheter) ou 0.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

Rule = Callable[[pd.DataFrame], np.ndarray]


def trend_mm200(s: pd.DataFrame) -> np.ndarray:
    """Suivi de tendance : au-dessus de la MM200 → achat, sinon vente."""
    return np.where(s["dist_sma_200"].to_numpy() > 0, 1, -1)


def momentum_24h(s: pd.DataFrame) -> np.ndarray:
    """Momentum : dans le sens du mouvement des 24 dernières bougies."""
    return np.sign(s["logret_24"].to_numpy()).astype(int)


def mean_reversion_4h(s: pd.DataFrame) -> np.ndarray:
    """Retour à la moyenne : contre le mouvement des 4 dernières bougies."""
    return -np.sign(s["logret_4"].to_numpy()).astype(int)


def always_long(s: pd.DataFrame) -> np.ndarray:
    """Toujours acheteur (le gold monte à long terme)."""
    return np.ones(len(s), dtype=int)


RULES: dict[str, Rule] = {
    "tendance_mm200": trend_mm200,
    "momentum_24h": momentum_24h,
    "retour_moyenne_4h": mean_reversion_4h,
    "toujours_long": always_long,
}
