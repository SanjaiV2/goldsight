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
    assert len(FEATURE_COLUMNS) == 45
    # après le préchauffage (volatilité réalisée sur 240 bougies), plus aucun NaN
    assert not f.iloc[300:].isna().any().any()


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


def test_volatilite_realisee_et_atr() -> None:
    close = list(100 * np.exp(np.cumsum(np.tile([0.01, -0.01], 150))))
    f = build_features(_bars(close))
    t = 280
    r = np.diff(np.log(close))
    assert f["rv_12"].iloc[t] == pytest.approx(np.sqrt(np.mean(r[t - 12 : t] ** 2)))
    assert f["rv_12"].iloc[t] == pytest.approx(0.01)
    assert f["abs_logret_4"].iloc[t] == pytest.approx(abs(np.log(close[t] / close[t - 4])))
    assert f["rv_ratio_12_240"].iloc[t] == pytest.approx(1.0)
    hl = np.log((np.array(close) + 1) / (np.array(close) - 1)) ** 2
    assert f["parkinson_24"].iloc[t] == pytest.approx(
        np.sqrt(hl[t - 23 : t + 1].mean() / (4 * np.log(2)))
    )


def test_saisonnalite_horaire_anticipe_les_heures_agitees() -> None:
    """Si 14 h UTC est toujours agitée, la feature `seas_next4` doit le savoir à 11 h
    (heures suivantes 12-15) mais pas à 2 h (heures suivantes 3-6)."""
    idx = pd.date_range("2025-01-01", periods=24 * 30, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    steps = rng.normal(0, 0.0005, len(idx))
    steps[idx.hour == 14] = 0.01 * rng.choice([-1, 1], (idx.hour == 14).sum())
    close = 2000 * np.exp(np.cumsum(steps))
    bars = pd.DataFrame(
        {"open": close, "high": close * 1.001, "low": close * 0.999, "close": close, "volume": 1.0},
        index=idx,
    )
    f = build_features(bars)
    last_day = f.iloc[-24:]
    at_11 = last_day[last_day.index.hour == 11]["seas_next4"].iloc[0]
    at_2 = last_day[last_day.index.hour == 2]["seas_next4"].iloc[0]
    assert at_11 > 3 * at_2
    assert at_11 == pytest.approx((0.01 + 3 * 0.0005 * np.sqrt(2 / np.pi)) / 4, rel=0.3)
    # l'heure courante ne voit que le passé : à 13 h, seas_cur ne contient pas l'agitation de 14 h
    assert last_day[last_day.index.hour == 13]["seas_cur"].iloc[0] < 0.002
