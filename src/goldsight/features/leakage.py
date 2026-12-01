"""Détecteur générique de fuite du futur, réutilisable pour toute nouvelle feature.

Principe : une feature causale à la ligne T ne doit pas changer si l'on modifie ou supprime
les bougies postérieures à T. On vérifie donc deux propriétés sur plusieurs instants T :

1. **troncature** : `builder(bars[:T])` donne, à la ligne T, la même valeur que
   `builder(bars)` à la ligne T ;
2. **perturbation** : remplacer toutes les bougies après T par des valeurs aléatoires ne
   change aucune feature aux lignes <= T.

Toute feature qui échoue à l'un des deux tests utilise au moins une bougie postérieure.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

FeatureBuilder = Callable[[pd.DataFrame], pd.DataFrame]


def _same(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> np.ndarray:
    """Égalité élément par élément, NaN == NaN, tolérance numérique minuscule."""
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    return np.isclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True)


def _perturb_after(bars: pd.DataFrame, pos: int, rng: np.random.Generator) -> pd.DataFrame:
    """Copie des bougies où tout ce qui suit la position `pos` est remplacé par du bruit
    (cohérent OHLC, pour que les calculs restent possibles)."""
    out = bars.copy()
    n = len(out) - pos - 1
    if n <= 0:
        return out
    base = out["close"].iloc[pos]
    close = base * np.exp(np.cumsum(rng.normal(0, 0.05, n)))
    open_ = close * np.exp(rng.normal(0, 0.01, n))
    out.iloc[pos + 1 :, out.columns.get_loc("open")] = open_
    out.iloc[pos + 1 :, out.columns.get_loc("close")] = close
    out.iloc[pos + 1 :, out.columns.get_loc("high")] = np.maximum(open_, close) * 1.02
    out.iloc[pos + 1 :, out.columns.get_loc("low")] = np.minimum(open_, close) * 0.98
    if "volume" in out:
        out.iloc[pos + 1 :, out.columns.get_loc("volume")] = rng.uniform(0, 1e6, n)
    return out


def find_leaky_features(
    builder: FeatureBuilder,
    bars: pd.DataFrame,
    positions: Sequence[int],
    seed: int = 0,
) -> set[str]:
    """Renvoie l'ensemble des colonnes produites par `builder` qui utilisent le futur."""
    rng = np.random.default_rng(seed)
    full = builder(bars)
    leaky: set[str] = set()

    for pos in positions:
        # 1) troncature : la dernière ligne calculée sur le passé seul
        truncated = builder(bars.iloc[: pos + 1]).iloc[-1]
        for col in full.columns:
            if not _same(truncated[col], full[col].iloc[pos]).all():
                leaky.add(col)

        # 2) perturbation : tout le passé (lignes <= pos) doit rester identique
        perturbed = builder(_perturb_after(bars, pos, rng))
        for col in full.columns:
            if not _same(perturbed[col].iloc[: pos + 1], full[col].iloc[: pos + 1]).all():
                leaky.add(col)

    return leaky
