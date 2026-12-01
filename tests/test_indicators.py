"""Valeurs des indicateurs sur des cas calculables à la main."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from goldsight.features.indicators import FEATURE_COLUMNS, build_features, rsi


def _bars(close: list[float]) -> pd.DataFrame:
    c = np.asarray(close, dtype=float)
    idx = pd.date_range("2025-01-06", periods=len(c), freq="h", tz="UTC")
    return pd.DataFrame(
        {"open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 1.0}, index=idx
    )


def test_colonnes_stables(long_gold_bars: pd.DataFrame) -> None:
    f = build_features(long_gold_bars)
    assert tuple(f.columns) == FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 32
    # après le préchauffage (MM200), plus aucun NaN
    assert not f.iloc[200:].isna().any().any()


def test_rsi_extremes() -> None:
    assert rsi(pd.Series(np.arange(1.0, 40.0))).iloc[-1] == pytest.approx(100.0)
    assert rsi(pd.Series(np.arange(40.0, 1.0, -1))).iloc[-1] == pytest.approx(0.0)
    assert rsi(pd.Series(np.full(40, 5.0))).iloc[-1] == pytest.approx(50.0)
    r = rsi(pd.Series(np.r_[np.arange(1.0, 20), np.arange(20.0, 1, -1)] * 1.0))
    assert ((r.dropna() >= 0) & (r.dropna() <= 100)).all()


def test_rendements_et_moyennes() -> None:
    close = list(np.linspace(100, 200, 300))
    f = build_features(_bars(close))
    t = 250
    assert f["logret_4"].iloc[t] == pytest.approx(np.log(close[t] / close[t - 4]))
    assert f["dist_sma_20"].iloc[t] == pytest.approx(close[t] / np.mean(close[t - 19 : t + 1]) - 1)
    assert f["range_pos_24"].iloc[t] == pytest.approx(
        (close[t] - (min(close[t - 23 : t + 1]) - 1)) / (close[t] + 1 - (close[t - 23] - 1))
    )


def test_calendrier_et_trous(gold_bars: pd.DataFrame) -> None:
    f = build_features(gold_bars)
    assert (f["hour_utc"] == gold_bars.index.hour).all()
    assert (f["day_of_week"] == gold_bars.index.day_of_week).all()
    monday = pd.Timestamp("2025-01-12 23:00", tz="UTC")  # réouverture dimanche soir
    assert f.loc[monday, "gap_hours"] == pytest.approx(50.0)
    assert f.loc[pd.Timestamp("2025-01-07 10:00", tz="UTC"), "gap_hours"] == 1.0
