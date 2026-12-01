"""Métriques honnêtes pour une prédiction à 3 classes (baisse=-1, neutre=0, hausse=1).

Pourquoi pas seulement l'accuracy : les classes sont déséquilibrées (hausse ~44-46 %,
neutre ~14 %). « Toujours hausse » obtient déjà ~45 % sans rien comprendre au marché.
On mesure donc :

- `accuracy` et `skill_vs_majority` = accuracy − accuracy de « toujours la classe
  majoritaire du train » sur le MÊME jeu (> 0 = on fait mieux que la baseline triviale) ;
- `balanced_accuracy` et `macro_f1` (insensibles au déséquilibre) ;
- `coverage` : part des échantillons où l'on émet un signal (hausse ou baisse) ;
- `signal_accuracy` : parmi les signaux émis, part où la vraie classe est la bonne. Un
  signal « hausse » suivi d'un mouvement neutre compte comme un **échec** (il ne paie pas
  les frais) — c'est la métrique qui compte pour le trading ;
- `signal_direction_rate` : même chose mais en ne regardant que le signe du rendement
  (plus indulgente, donnée pour information) ;
- `log_loss` / `brier` si le modèle sort des probabilités, comparés à la « climatologie »
  (prédire toujours les fréquences du train) ;
- un **intervalle de confiance par bootstrap en blocs** (blocs = semaines) : les
  échantillons horaires se chevauchent (horizon 4 h) et sont autocorrélés, un intervalle
  binomial naïf serait trop optimiste.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)

CLASSES: tuple[int, int, int] = (-1, 0, 1)  # baisse, neutre, hausse
CLASS_NAMES: dict[int, str] = {-1: "baisse", 0: "neutre", 1: "hausse"}


def brier_multiclass(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Score de Brier multi-classe (moyenne de la somme des écarts au carré, 0 = parfait)."""
    onehot = (np.asarray(y_true)[:, None] == np.asarray(CLASSES)[None, :]).astype(float)
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


@dataclass
class EvalResult:
    metrics: dict[str, float]
    confusion: np.ndarray  # lignes = vraie classe (-1, 0, 1), colonnes = prédite
    extras: dict[str, object] = field(default_factory=dict)

    def confusion_frame(self) -> pd.DataFrame:
        names = [CLASS_NAMES[c] for c in CLASSES]
        return pd.DataFrame(
            self.confusion,
            index=pd.Index([f"vrai {n}" for n in names]),
            columns=pd.Index([f"prédit {n}" for n in names]),
        )


def signal_stats(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, int]:
    """(accuracy des signaux non-neutres, nombre de signaux)."""
    sig = y_pred != 0
    n = int(sig.sum())
    return (float(np.mean(y_true[sig] == y_pred[sig])) if n else float("nan")), n


def evaluate(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    majority_class: int,
    future_return: np.ndarray | pd.Series | None = None,
    proba: np.ndarray | None = None,
    train_frequencies: np.ndarray | None = None,
) -> EvalResult:
    """Calcule toutes les métriques sur un jeu d'évaluation.

    `majority_class` : classe majoritaire du **train** (pas du jeu évalué : on ne la
    connaît pas à l'avance). `train_frequencies` : fréquences des classes du train, dans
    l'ordre CLASSES, pour la climatologie.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    acc = float(np.mean(yt == yp))
    maj_acc = float(np.mean(yt == majority_class))
    sig_acc, n_sig = signal_stats(yt, yp)
    m: dict[str, float] = {
        "n": float(len(yt)),
        "accuracy": acc,
        "majority_accuracy": maj_acc,
        "skill_vs_majority": acc - maj_acc,
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, labels=list(CLASSES), average="macro", zero_division=0)),
        "coverage": float(np.mean(yp != 0)),
        "n_signals": float(n_sig),
        "signal_accuracy": sig_acc,
    }
    if future_return is not None:
        ret = np.asarray(future_return, dtype=float)
        sig = yp != 0
        m["signal_direction_rate"] = (
            float(np.mean(np.sign(ret[sig]) == yp[sig])) if sig.any() else float("nan")
        )
    if proba is not None:
        m["log_loss"] = float(log_loss(yt, proba, labels=list(CLASSES)))
        m["brier"] = brier_multiclass(yt, proba)
        # diagnostic fixé À L'AVANCE (pas optimisé) : les 20 % de signaux les plus confiants
        sig = yp != 0
        if sig.sum() >= 50:
            conf = proba.max(axis=1)
            cut = np.quantile(conf[sig], 0.8)
            top = sig & (conf >= cut)
            m["signal_accuracy_top20"] = float(np.mean(yt[top] == yp[top]))
    if train_frequencies is not None:
        clim = np.tile(np.asarray(train_frequencies, dtype=float), (len(yt), 1))
        m["climatology_log_loss"] = float(log_loss(yt, clim, labels=list(CLASSES)))
        m["climatology_brier"] = brier_multiclass(yt, clim)
    cm = confusion_matrix(yt, yp, labels=list(CLASSES))
    return EvalResult(metrics=m, confusion=cm)


def block_bootstrap_ci(
    statistic: Callable[[np.ndarray], float],
    blocks: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """IC (1-alpha) d'une statistique par bootstrap en blocs.

    `statistic(idx)` calcule la statistique sur les lignes d'indices `idx` ; `blocks` donne
    l'identifiant de bloc (ex. semaine) de chaque ligne. On tire des blocs entiers avec remise
    pour préserver l'autocorrélation à l'intérieur d'un bloc.
    """
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(blocks, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(uniq))]
    stats = np.empty(n_boot)
    for b in range(n_boot):
        picked = rng.integers(0, len(uniq), len(uniq))
        stats[b] = statistic(np.concatenate([members[k] for k in picked]))
    lo, hi = np.nanquantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def week_blocks(index: pd.DatetimeIndex) -> np.ndarray:
    """Identifiant de semaine (lundi) pour le bootstrap en blocs."""
    return np.asarray(index.tz_convert("UTC").tz_localize(None).to_period("W").astype(str))
