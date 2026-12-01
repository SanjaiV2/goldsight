"""Labels : direction du gold entre la clôture de la bougie T et celle de la bougie T+4 h.

- La bougie cible est cherchée par **horodatage exact** `T + 4 h`, jamais par décalage de
  lignes (`shift(-4)` sauterait les trous et mélangerait des horizons différents).
- Si la bougie `T + 4 h` n'existe pas (pause quotidienne, week-end, férié, bougie retirée
  au nettoyage), l'échantillon est **abandonné** : on n'approxime jamais la cible.
- `rendement = close(T+4h) / close(T) - 1` ; au-dessus de `+seuil` → hausse, en dessous de
  `-seuil` → baisse, sinon (bornes incluses) → neutre.

Horizon réel : la décision est prise à la clôture de T (horloge T+1 h) et la cible est la
clôture de la bougie T+4 h (horloge T+5 h) : exactement 4 heures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from goldsight.config import HORIZON_HOURS, NEUTRAL_THRESHOLD

HAUSSE, BAISSE, NEUTRE = "hausse", "baisse", "neutre"
LABEL_CODES: dict[str, int] = {BAISSE: -1, NEUTRE: 0, HAUSSE: 1}
LABEL_DTYPE = pd.CategoricalDtype([BAISSE, NEUTRE, HAUSSE])


def classify_return(future_return: pd.Series, threshold: float) -> pd.Series:
    """Convertit un rendement en classe hausse / baisse / neutre."""
    if threshold < 0:
        raise ValueError("Le seuil doit être positif ou nul.")
    labels = np.select(
        [future_return > threshold, future_return < -threshold], [HAUSSE, BAISSE], NEUTRE
    )
    return pd.Series(labels, index=future_return.index).astype(LABEL_DTYPE)


def make_labels(
    bars: pd.DataFrame,
    horizon_hours: int = HORIZON_HOURS,
    threshold: float = NEUTRAL_THRESHOLD,
) -> pd.DataFrame:
    """Une ligne par bougie T dont la bougie T+horizon existe ; les autres sont abandonnées.

    Colonnes : target_time, close, close_future, future_return, move_abs, label,
    label_code.
    """
    if not bars.index.is_unique or not bars.index.is_monotonic_increasing:
        raise ValueError("Index des bougies non trié ou avec doublons.")

    target_time = bars.index + pd.Timedelta(hours=horizon_hours)
    # Recherche par horodatage exact : NaN si la bougie cible n'existe pas.
    close_future = bars["close"].reindex(target_time).to_numpy()

    out = pd.DataFrame(
        {
            "target_time": target_time,
            "close": bars["close"].to_numpy(),
            "close_future": close_future,
        },
        index=bars.index,
    )
    out = out[out["close_future"].notna()].copy()
    out["future_return"] = out["close_future"] / out["close"] - 1
    # ampleur du mouvement (pivot « notable / calme ») — cible de régression pour plus tard
    out["move_abs"] = out["future_return"].abs()
    out["label"] = classify_return(out["future_return"], threshold)
    out["label_code"] = out["label"].map(LABEL_CODES).astype("int8")
    return out
