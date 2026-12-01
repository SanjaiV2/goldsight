"""Fixtures communes : bougies H1 synthétiques qui imitent les horaires réels du gold."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_ohlc(index: pd.DatetimeIndex, seed: int = 0) -> pd.DataFrame:
    """Marche aléatoire OHLC cohérente (high >= open/close >= low) sur l'index donné."""
    rng = np.random.default_rng(seed)
    close = 2000 + np.cumsum(rng.normal(0, 2, len(index)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0, 1, len(index))
    low = np.minimum(open_, close) - rng.uniform(0, 1, len(index))
    df = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": rng.uniform(100, 1000, len(index)),
        },
        index=index,
    )
    df.index.name = "timestamp"
    return df


def gold_week_index(
    start: str = "2025-01-05 23:00", end: str = "2025-01-17 21:00"
) -> pd.DatetimeIndex:
    """Cotation type du gold : dimanche 23 h → vendredi 21 h UTC,
    pause quotidienne à 22 h UTC, week-end fermé (deux semaines par défaut)."""
    full = pd.date_range(start, end, freq="h", tz="UTC")
    keep = ~(
        (full.day_of_week == 5)
        | ((full.day_of_week == 6) & (full.hour < 23))
        | ((full.day_of_week == 4) & (full.hour > 21))
        | (full.hour == 22)
    )
    return full[keep]


@pytest.fixture
def gold_bars() -> pd.DataFrame:
    return make_ohlc(gold_week_index())


@pytest.fixture
def long_gold_bars() -> pd.DataFrame:
    """~10 semaines de bougies : assez pour dépasser le préchauffage de la MM200."""
    return make_ohlc(gold_week_index("2024-11-03 23:00", "2025-01-17 21:00"), seed=1)
