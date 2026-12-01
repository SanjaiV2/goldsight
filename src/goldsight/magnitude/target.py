"""Cible « mouvement notable » vs « calme » sur T → T+4 h.

- `move_abs = |close(T+4h) / close(T) − 1|`, calculé dans `features/labels.py` par
  horodatage exact (échantillon abandonné si la bougie T+4 h manque).
- Variante (a), binaire : `notable = move_abs > seuil`.
- Variante (b), régression : `move_abs` lui-même (préparée, pas encore modélisée).

Le seuil = quantile `q` (médiane par défaut) des `move_abs` **de la partie entraînement**.
C'est la « volatilité typique » ; il est recalculé dans chaque pli de la validation
glissante à partir de son seul train. Le fixer sur tout le jeu de données ferait entrer des
statistiques de la période évaluée dans les labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_QUANTILE = 0.5
NOTABLE, CALME = "notable", "calme"


def notable_threshold(train_moves: pd.Series, quantile: float = DEFAULT_QUANTILE) -> float:
    """Seuil d'ampleur appris sur le train uniquement."""
    if not 0 < quantile < 1:
        raise ValueError("Le quantile doit être strictement entre 0 et 1.")
    if train_moves.isna().any() or (train_moves < 0).any():
        raise ValueError("Ampleurs invalides (NaN ou négatives).")
    return float(np.quantile(train_moves.to_numpy(), quantile))


def binarize(moves: pd.Series, threshold: float) -> pd.Series:
    """1 = mouvement notable (strictement au-dessus du seuil), 0 = calme."""
    return (moves > threshold).astype("int8")


def regression_target(moves: pd.Series) -> pd.Series:
    """Variante (b) : log de l'ampleur (distribution très asymétrique → log), pour plus tard."""
    return np.log(moves.clip(lower=1e-6))
