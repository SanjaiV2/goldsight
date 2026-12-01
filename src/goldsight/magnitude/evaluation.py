"""Métriques pour la cible binaire « notable » (1) / « calme » (0).

- `accuracy` (décision à p > 0,5), `balanced_accuracy`, matrice de confusion ;
- `auc` : capacité à **classer** les heures agitées avant les calmes, indépendamment du
  seuil de décision et de la calibration ;
- `log_loss` et `brier` : qualité des probabilités (règles de score propres) ;
- `ece` (erreur de calibration attendue) + table de fiabilité par déciles : quand on dit
  60 %, est-ce notable 60 % du temps ?
- comparaisons **appariées** modèle − baseline avec IC 95 % par bootstrap en blocs
  hebdomadaires (les échantillons horaires se chevauchent et sont autocorrélés).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)

from goldsight.models.evaluation import block_bootstrap_ci

P_CLIP = 1e-6


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Déciles de probabilité prédite : proba moyenne prédite vs fréquence observée."""
    frame = pd.DataFrame({"y": y, "p": p})
    frame["bin"] = pd.qcut(frame["p"], n_bins, labels=False, duplicates="drop")
    return (
        frame.groupby("bin")
        .agg(p_moyenne=("p", "mean"), frequence_observee=("y", "mean"), n=("y", "size"))
        .reset_index(drop=True)
    )


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    t = reliability_table(y, p, n_bins)
    return float(np.sum(t["n"] / t["n"].sum() * (t["p_moyenne"] - t["frequence_observee"]).abs()))


def evaluate_binary(y: np.ndarray | pd.Series, p: np.ndarray) -> dict[str, Any]:
    yt = np.asarray(y, dtype=int)
    pp = np.clip(np.asarray(p, dtype=float), P_CLIP, 1 - P_CLIP)
    pred = (pp > 0.5).astype(int)
    single_class = len(np.unique(yt)) < 2
    return {
        "n": float(len(yt)),
        "notable_rate": float(yt.mean()),
        "predicted_notable_rate": float(pred.mean()),
        "accuracy": float(np.mean(pred == yt)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, pred)),
        "auc": float("nan") if single_class else float(roc_auc_score(yt, pp)),
        "log_loss": float(log_loss(yt, pp, labels=[0, 1])),
        "brier": float(brier_score_loss(yt, pp)),
        "ece": expected_calibration_error(yt, pp),
        "confusion": confusion_matrix(yt, pred, labels=[0, 1]).tolist(),
    }


def _ll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, P_CLIP, 1 - P_CLIP)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired_comparison(
    y: np.ndarray, p_model: np.ndarray, p_base: np.ndarray, blocks: np.ndarray, n_boot: int = 1000
) -> dict[str, dict[str, float]]:
    """Écarts modèle − baseline (positif = le modèle fait mieux), avec IC 95 %."""
    y = np.asarray(y, dtype=int)
    ll_gain = _ll(y, p_base) - _ll(y, p_model)  # baisse du log-loss par échantillon
    correct_gain = ((p_model > 0.5) == y).astype(float) - ((p_base > 0.5) == y).astype(float)

    def auc_gain(idx: np.ndarray) -> float:
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            return np.nan
        return float(roc_auc_score(yy, p_model[idx]) - roc_auc_score(yy, p_base[idx]))

    out = {}
    for name, stat in (
        ("auc", auc_gain),
        ("log_loss", lambda idx: float(ll_gain[idx].mean())),
        ("accuracy", lambda idx: float(correct_gain[idx].mean())),
    ):
        lo, hi = block_bootstrap_ci(stat, blocks, n_boot=n_boot)
        out[name] = {"delta": stat(np.arange(len(y))), "ci_low": lo, "ci_high": hi}
    return out
