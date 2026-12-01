"""Coûts de transaction réalistes : spread mesuré, swap, commission.

Spread
------
Mesuré bougie par bougie sur Dukascopy : `spread = (ask_close − bid_close) / bid_close`.
Les prix du jeu de données sont côté **bid**, donc :
- achat (long) : entrée à l'ask de T = bid_T·(1 + s_T), sortie au bid de T+4 h ;
- vente (short) : entrée au bid de T, rachat à l'ask de T+4 h = bid_{T+4}·(1 + s_{T+4}).
Un aller-retour coûte donc ~1 spread. Sur 2016 → juin 2025 : médiane ~2 bps (0,33 $),
plus large à la pause quotidienne (20-21 h UTC). Le brut ask n'est téléchargé que jusqu'au
début du coffre-fort : la période du coffre-fort n'est pas sur le disque côté ask.

Swap (financement overnight)
----------------------------
Une position ouverte au passage de 17 h New York (rollover) paie un jour de financement ;
le mercredi compte triple (week-end). Hypothèse PRUDENTE et documentée : 1,5 bp par nuit
(~4 %/an), facturé aux longs comme aux shorts (chez beaucoup de brokers les deux côtés
paient sur le gold). Un trade de 4 h ne traverse au plus qu'un rollover.

Scénarios : `CostModel(spread_multiplier=1)` = spread Dukascopy (proche d'un compte ECN) ;
`spread_multiplier=2` = compte « standard » de broker retail, plus cher.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from goldsight.config import HOLDOUT_START, RAW_DIR
from goldsight.data.storage import load_raw

ROLLOVER_TZ = "America/New_York"
ROLLOVER_HOUR = 17
WEDNESDAY = 2


@dataclass(frozen=True)
class CostModel:
    spread_multiplier: float = 1.0
    swap_bps_per_night: float = 1.5
    commission_bps: float = 0.0

    def scaled(self, factor: float) -> CostModel:
        """Scénario de stress : tous les coûts multipliés par `factor`."""
        return CostModel(
            self.spread_multiplier * factor,
            self.swap_bps_per_night * factor,
            self.commission_bps * factor,
        )


def load_spread(
    bid_path: Path | None = None,
    ask_path: Path | None = None,
    holdout_start: str = HOLDOUT_START,
) -> pd.Series:
    """Spread relatif par bougie (index UTC), STRICTEMENT avant le coffre-fort."""
    bid_path = bid_path or max(
        RAW_DIR.glob("dukascopy_xauusd_h1_*.parquet"), key=lambda p: p.stat().st_size
    )
    ask_path = ask_path or max(
        RAW_DIR.glob("dukascopy-ask_xauusd_h1_*.parquet"), key=lambda p: p.stat().st_size
    )
    bid, _ = load_raw(bid_path)
    ask, _ = load_raw(ask_path)
    limit = pd.Timestamp(holdout_start, tz="UTC")
    bid_close = bid.loc[bid.index < limit, "close"]
    ask_close = ask.loc[ask.index < limit, "close"].reindex(bid_close.index)
    spread = ((ask_close - bid_close) / bid_close).dropna()
    if (spread < 0).any():
        raise ValueError("Spread négatif : bid/ask désalignés.")
    spread.name = "spread"
    return spread


def rollover_weight(entry: pd.DatetimeIndex, exit_: pd.DatetimeIndex) -> np.ndarray:
    """Nombre de jours de swap dus par trade : 0, 1, ou 3 si le rollover franchi est un mercredi.

    Le rollover est à 17 h heure de New York (donc 21 h ou 22 h UTC selon l'heure d'été).
    """
    entry_ny = entry.tz_convert(ROLLOVER_TZ)
    exit_ny = exit_.tz_convert(ROLLOVER_TZ)
    day = entry_ny.tz_localize(None).normalize()
    candidate = (day + pd.Timedelta(hours=ROLLOVER_HOUR)).tz_localize(
        ROLLOVER_TZ, ambiguous="NaT", nonexistent="shift_forward"
    )
    before = candidate <= entry_ny
    candidate = candidate.where(~before, candidate + pd.Timedelta(days=1))
    crosses = np.asarray(candidate <= exit_ny) & np.asarray(candidate.notna())
    weight = np.where(np.asarray(candidate.day_of_week) == WEDNESDAY, 3.0, 1.0)
    return np.where(crosses, weight, 0.0)


def net_returns(samples: pd.DataFrame, costs: CostModel) -> tuple[np.ndarray, np.ndarray]:
    """Rendements nets (long, short) de chaque échantillon s'il était tradé.

    Entrée à la clôture de la bougie T (horloge T+1 h), sortie à la clôture de T+4 h
    (horloge T+5 h). Colonnes requises : close, close_future, spread_entry, spread_exit,
    target_time.
    """
    bid_in = samples["close"].to_numpy()
    bid_out = samples["close_future"].to_numpy()
    s_in = samples["spread_entry"].to_numpy() * costs.spread_multiplier
    s_out = samples["spread_exit"].to_numpy() * costs.spread_multiplier
    entry_clock = samples.index + pd.Timedelta(hours=1)
    exit_clock = pd.DatetimeIndex(samples["target_time"]) + pd.Timedelta(hours=1)
    fixed = (
        rollover_weight(entry_clock, exit_clock) * costs.swap_bps_per_night + costs.commission_bps
    ) * 1e-4
    long_net = bid_out / (bid_in * (1 + s_in)) - 1 - fixed
    short_net = (bid_in - bid_out * (1 + s_out)) / bid_in - fixed
    return long_net, short_net
