"""Règle de trading papier, frais et taille de position : tout est déclaré ici, à l'avance.

Règle (configurable, figée au lancement d'une session) :
- à chaque bougie H1 close T, si P(notable) ≥ `threshold` (défaut 60 %), position simulée
  dans le sens de la tendance récente = signe du rendement des `lookback` dernières bougies
  (défaut 24, soit la règle « momentum_24h » de la phase 3 ; compté en bougies comme
  `logret_24`, pas en heures d'horloge) ;
- entrée au close (bid) de T, sortie au close (bid) de T+4 h ; une seule position à la fois
  (comme le moteur de la phase 3 : pas d'empilement de positions qui se chevauchent).

Frais (en rendement, par aller-retour) :
- spread : 1,96 bp = médiane mesurée bid/ask Dukascopy en phase 3 (2016 → juin 2025) ; les
  prix étant côté bid, un aller-retour paie un spread ;
- swap : 1,5 bp par rollover (17 h New York) franchi, ×3 le mercredi (même hypothèse prudente
  que la phase 3). Mettre `swap_bps=0` pour ne compter que le spread.

Taille : `fixe` (1) par défaut. Options :
- `vol_inverse` : taille ∝ 1 / ampleur prédite (risque constant, l'usage (b) de la phase 3) ;
- `vol_proportionnelle` : taille ∝ ampleur prédite (plus gros quand ça bouge beaucoup).
Les deux sont normalisées par l'ampleur prédite TYPIQUE (médiane hors échantillon sur la
période de développement) et bornées à [0,25 ; 4] : l'exposition moyenne reste ≈ 1.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from goldsight.backtest.costs import rollover_weight

Sizing = Literal["fixe", "vol_inverse", "vol_proportionnelle"]
SIZINGS: tuple[str, ...] = ("fixe", "vol_inverse", "vol_proportionnelle")

SPREAD_BPS_PHASE3 = 1.96  # médiane mesurée (reports/phase3.md)
SWAP_BPS_PHASE3 = 1.5
SIZE_CLIP = (0.25, 4.0)
HORIZON = pd.Timedelta(hours=4)
BAR = pd.Timedelta(hours=1)


@dataclass(frozen=True)
class PaperConfig:
    threshold: float = 0.60
    lookback: int = 24
    sizing: Sizing = "fixe"
    spread_bps: float = SPREAD_BPS_PHASE3
    swap_bps: float = SWAP_BPS_PHASE3

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("Le seuil doit être strictement entre 0 et 1.")
        if not 1 <= self.lookback <= 240:
            raise ValueError("La tendance se mesure sur 1 à 240 bougies.")
        if self.sizing not in SIZINGS:
            raise ValueError(f"Taille inconnue : {self.sizing} (choix : {SIZINGS}).")
        if self.spread_bps < 0 or self.swap_bps < 0:
            raise ValueError("Les frais ne peuvent pas être négatifs.")

    @classmethod
    def from_env(cls) -> PaperConfig:
        """Valeurs par défaut surchargées par PAPER_THRESHOLD, PAPER_LOOKBACK, PAPER_SIZING,
        PAPER_SPREAD_BPS, PAPER_SWAP_BPS."""
        env = os.environ
        return cls(
            threshold=float(env.get("PAPER_THRESHOLD", cls.threshold)),
            lookback=int(env.get("PAPER_LOOKBACK", cls.lookback)),
            sizing=env.get("PAPER_SIZING", cls.sizing),  # type: ignore[arg-type]
            spread_bps=float(env.get("PAPER_SPREAD_BPS", cls.spread_bps)),
            swap_bps=float(env.get("PAPER_SWAP_BPS", cls.swap_bps)),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def trend_return(closes: pd.Series, lookback: int) -> float | None:
    """Log-rendement des `lookback` dernières bougies closes (≤ T). None si trop court."""
    if len(closes) <= lookback:
        return None
    last, past = float(closes.iloc[-1]), float(closes.iloc[-1 - lookback])
    return float(np.log(last / past))


def direction_from(trend: float | None) -> int:
    """+1 achat, -1 vente, 0 aucune tendance (pas de trade)."""
    if trend is None or trend == 0 or not np.isfinite(trend):
        return 0
    return 1 if trend > 0 else -1


def position_size(sizing: str, pred_move: float | None, reference: float | None) -> float:
    """Taille de la position (1 = nominal de référence)."""
    if sizing == "fixe":
        return 1.0
    if pred_move is None or reference is None or pred_move <= 0 or reference <= 0:
        raise ValueError("Taille selon la volatilité : ampleur prédite indisponible.")
    raw = reference / pred_move if sizing == "vol_inverse" else pred_move / reference
    return float(np.clip(raw, *SIZE_CLIP))


def trade_cost(entry_bar: pd.Timestamp, spread_bps: float, swap_bps: float) -> float:
    """Frais d'un aller-retour (en rendement) pour une entrée à la clôture de `entry_bar`.

    Entrée à l'horloge T+1 h, sortie à l'horloge T+5 h (clôture de la bougie T+4 h).
    """
    entry = pd.DatetimeIndex([entry_bar + BAR])
    exit_ = pd.DatetimeIndex([entry_bar + HORIZON + BAR])
    nights = float(rollover_weight(entry, exit_)[0])
    return (spread_bps + nights * swap_bps) * 1e-4
