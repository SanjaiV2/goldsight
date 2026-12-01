"""Données en direct : dernières bougies H1 du gold → features de la dernière bougie close.

- Source : Dukascopy XAU/USD (côté bid), la même que pour l'entraînement.
- Seules les bougies TERMINÉES sont utilisées : une bougie ouverte à t est close à t + 1 h.
  On n'utilise donc jamais une bougie en cours (ce serait une donnée incomplète).
- Le marché est considéré ouvert si la dernière bougie close l'a été il y a moins de
  `MARKET_OPEN_LAG` (sinon : week-end, férié, pause) — pas de prédiction dans ce cas.
- Aucune prédiction rétroactive : le radar ne fait que des prédictions sur la dernière
  bougie close, au moment présent.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

import pandas as pd

from goldsight.data.cleaning import clean_bars
from goldsight.data.sources import fetch_dukascopy
from goldsight.features.indicators import build_features

logger = logging.getLogger(__name__)

HISTORY_DAYS = 45  # assez pour la volatilité réalisée sur 240 bougies et la saisonnalité 20 j
MARKET_OPEN_LAG = timedelta(hours=2)
BAR = timedelta(hours=1)
CACHE_TTL = timedelta(minutes=5)

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(UTC)


class BarProvider(Protocol):
    def get_bars(self, start: datetime, end: datetime) -> pd.DataFrame: ...


class DukascopyProvider:
    """Bougies H1 Dukascopy nettoyées, avec un petit cache (évite de re-télécharger à chaque
    affichage de la page)."""

    def __init__(
        self, fetch: Callable[[datetime, datetime], pd.DataFrame] = fetch_dukascopy
    ) -> None:
        self._fetch = fetch
        self._lock = threading.Lock()
        self._cache: tuple[datetime, datetime, datetime, pd.DataFrame] | None = None

    def get_bars(self, start: datetime, end: datetime) -> pd.DataFrame:
        now = utc_now()
        with self._lock:
            if self._cache is not None:
                c_start, c_end, fetched, df = self._cache
                if c_start <= start and end <= c_end + CACHE_TTL and now - fetched < CACHE_TTL:
                    return df[(df.index >= start) & (df.index < end)]
            bars, _ = clean_bars(self._fetch(start, end))
            self._cache = (start, end, now, bars)
            return bars


def complete_bars(bars: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Garde uniquement les bougies closes à `now` (ouverture + 1 h <= now)."""
    return bars[bars.index + BAR <= now]


@dataclass(frozen=True)
class Snapshot:
    """État du marché au moment présent."""

    now: datetime
    market_open: bool
    bar_time: pd.Timestamp | None  # ouverture de la dernière bougie close
    price: float | None  # close (bid) de cette bougie
    features: pd.DataFrame | None  # une ligne : features de la dernière bougie close
    bars: pd.DataFrame  # bougies closes récentes (pour le graphique)

    @property
    def target_time(self) -> pd.Timestamp | None:
        return None if self.bar_time is None else self.bar_time + pd.Timedelta(hours=4)


def take_snapshot(
    provider: BarProvider, now: datetime, history_days: int = HISTORY_DAYS
) -> Snapshot:
    bars = complete_bars(provider.get_bars(now - timedelta(days=history_days), now), now)
    if bars.empty:
        return Snapshot(now, False, None, None, None, bars)
    last = bars.index.max()
    market_open = now - (last.to_pydatetime() + BAR) < MARKET_OPEN_LAG
    feats = build_features(bars).loc[[last]]
    return Snapshot(now, market_open, last, float(bars["close"].iloc[-1]), feats, bars)
