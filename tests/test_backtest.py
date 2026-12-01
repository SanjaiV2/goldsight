"""Tests de la phase 3 : coûts, moteur de backtest, protocole et honnêteté."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from goldsight.backtest import experiment as exp
from goldsight.backtest.costs import CostModel, load_spread, net_returns, rollover_weight
from goldsight.backtest.engine import (
    max_drawdown,
    next_entry_index,
    random_same_frequency,
    run_backtest,
    select_trades,
    worst_losing_streak,
)
from goldsight.backtest.strategies import RULES
from goldsight.data.storage import save_raw
from goldsight.features.indicators import FEATURE_COLUMNS
from goldsight.split import HoldoutLeakError, split_train_test

FEATURES = list(FEATURE_COLUMNS)


def ts(s: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(s, tz="UTC")])


# ------------------------------------------------------------------ coûts


def test_rollover_17h_new_york_et_mercredi_triple() -> None:
    # hiver (EST) : 17 h NY = 22 h UTC
    assert rollover_weight(ts("2025-01-07 21:30"), ts("2025-01-08 01:30"))[0] == 1  # mardi
    assert rollover_weight(ts("2025-01-08 21:30"), ts("2025-01-09 01:30"))[0] == 3  # mercredi
    assert rollover_weight(ts("2025-01-07 22:30"), ts("2025-01-08 02:30"))[0] == 0  # après
    # été (EDT) : 17 h NY = 21 h UTC
    assert rollover_weight(ts("2025-07-08 20:30"), ts("2025-07-09 00:30"))[0] == 1
    assert rollover_weight(ts("2025-07-08 21:30"), ts("2025-07-09 01:30"))[0] == 0
    assert rollover_weight(ts("2025-07-08 10:00"), ts("2025-07-08 14:00"))[0] == 0


def test_rendements_nets_long_et_short() -> None:
    idx = pd.DatetimeIndex([pd.Timestamp("2025-01-07 10:00", tz="UTC")])
    s = pd.DataFrame(
        {
            "close": [2000.0],
            "close_future": [2010.0],
            "spread_entry": [2e-4],
            "spread_exit": [3e-4],
            "target_time": idx + pd.Timedelta(hours=4),
        },
        index=idx,
    )
    ln, sn = net_returns(s, CostModel(swap_bps_per_night=1.5))  # pas de rollover à 11-15 h
    assert ln[0] == pytest.approx(2010 / (2000 * 1.0002) - 1)
    assert sn[0] == pytest.approx((2000 - 2010 * 1.0003) / 2000)
    ln2, _ = net_returns(s, CostModel(spread_multiplier=2, commission_bps=1))
    assert ln2[0] == pytest.approx(2010 / (2000 * 1.0004) - 1 - 1e-4)
    # sans mouvement, un aller-retour coûte exactement ~1 spread
    flat = s.assign(close_future=2000.0)
    ln0, sn0 = net_returns(flat, CostModel())
    assert ln0[0] == pytest.approx(-2e-4, rel=1e-3) and sn0[0] == pytest.approx(-3e-4)


def test_spread_jamais_dans_le_coffre_fort(tmp_path: Path) -> None:
    idx = pd.date_range("2025-06-29", "2025-07-03", freq="h", tz="UTC", name="timestamp")
    bid = pd.DataFrame({c: 2000.0 for c in ("open", "high", "low", "close")}, index=idx).assign(
        volume=1.0
    )
    ask = bid + 0.4
    start, end = datetime(2025, 6, 29, tzinfo=UTC), datetime(2025, 7, 3, tzinfo=UTC)
    pb = save_raw(bid, "dukascopy", start, end, raw_dir=tmp_path)
    pa = save_raw(ask, "dukascopy-ask", start, end, raw_dir=tmp_path)
    spread = load_spread(pb, pa)
    assert spread.index.max() < pd.Timestamp("2025-07-01", tz="UTC")
    assert spread.iloc[0] == pytest.approx(0.4 / 2000)


# ------------------------------------------------------------------ moteur


def _hourly(n: int, ret: np.ndarray | None = None) -> pd.DataFrame:
    idx = pd.date_range("2024-01-08", periods=n, freq="h", tz="UTC")
    r = np.zeros(n) if ret is None else ret
    return pd.DataFrame(
        {
            "close": 2000.0,
            "close_future": 2000.0 * (1 + r),
            "future_return": r,
            "target_time": idx + pd.Timedelta(hours=4),
        },
        index=idx,
    )


def test_une_position_a_la_fois() -> None:
    s = _hourly(20)
    picked = select_trades(np.ones(20, dtype=bool), next_entry_index(s))
    assert picked.tolist() == [0, 4, 8, 12, 16]
    take = np.zeros(20, dtype=bool)
    take[[1, 2, 3, 6]] = True
    assert select_trades(take, next_entry_index(s)).tolist() == [1, 6]


def test_pnl_drawdown_et_serie_de_pertes() -> None:
    assert max_drawdown(np.array([1, -2, 1, -1, 3.0])) == pytest.approx(2.0)
    assert max_drawdown(np.array([1.0, 2.0])) == 0.0
    assert worst_losing_streak(np.array([1, -1, -1, 2, -1, -1, -1.0])) == 3
    r = np.tile([0.01, 0, 0, 0], 5)
    s = _hourly(20, r)
    res = run_backtest(s, np.ones(20, dtype=int), np.ones(20, dtype=bool), r - 1e-4, -r - 1e-4)
    assert res.metrics["n_trades"] == 5
    assert res.metrics["mean_net_bps"] == pytest.approx(99.0)
    assert res.metrics["mean_cost_bps"] == pytest.approx(1.0)


def test_aleatoire_meme_nombre_de_trades() -> None:
    net = np.array([0.01, -0.01, 0.02, -0.02, 0.0])
    sims = random_same_frequency(net, 5, n_sims=3)
    assert np.allclose(sims, 0.0)  # tous les trades → total identique à chaque tirage
    sims = random_same_frequency(net, 2, n_sims=200, seed=1)
    assert sims.min() >= (-0.03) * 100 - 1e-9 and sims.max() <= 0.03 * 100 + 1e-9
    assert abs(sims.mean() - 2 * net.mean() * 100) < 0.3  # espérance = k × moyenne


def test_filtre_selectif_ne_bat_pas_le_hasard_par_simple_economie_de_frais() -> None:
    """Le biais corrigé : un filtre qui ne fait que trader MOINS ne doit pas battre un hasard
    à nombre de trades égal (mêmes trades en moyenne, même coût par trade)."""
    rng = np.random.default_rng(3)
    net = rng.normal(0, 0.002, 5000) - 0.0002  # aucune information, coût 2 bps
    chosen = net[rng.random(5000) < 0.3]  # « filtre » aléatoire : 30 % des trades
    sims = random_same_frequency(net, len(chosen), n_sims=300)
    assert 0.01 < np.mean(sims < chosen.sum() * 100) < 0.99


def test_regles_directionnelles() -> None:
    s = pd.DataFrame(
        {"dist_sma_200": [0.1, -0.1], "logret_24": [-0.01, 0.02], "logret_4": [0.01, -0.01]}
    )
    assert RULES["tendance_mm200"](s).tolist() == [1, -1]
    assert RULES["momentum_24h"](s).tolist() == [-1, 1]
    assert RULES["retour_moyenne_4h"](s).tolist() == [-1, 1]
    assert RULES["toujours_long"](s).tolist() == [1, 1]


# ------------------------------------------------------------------ protocole et honnêteté


def world(edge: float, seed: int = 0, end: str = "2025-06-20") -> pd.DataFrame:
    """Échantillons toutes les 4 h. Volatilité σ en grappes, mesurée par `rv_12`.
    Avec `edge` > 0, le momentum 24 h a raison avec probabilité 0,5 + edge."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2016-01-04", end, freq="4h", tz="UTC", name="timestamp")
    n = len(idx)
    ls = np.zeros(n)
    for t in range(1, n):
        ls[t] = 0.97 * ls[t - 1] + rng.normal(0, 0.2)
    sigma = 0.002 * np.exp(ls)
    df = pd.DataFrame(rng.normal(0, 1, (n, len(FEATURES))), index=idx, columns=FEATURES)
    df["hour_utc"], df["day_of_week"] = idx.hour.astype(float), idx.day_of_week.astype(float)
    df["rv_12"] = sigma
    df["atr_14_pct"] = sigma * np.exp(rng.normal(0, 0.3, n))
    mom = np.sign(df["logret_24"].to_numpy())
    right = rng.random(n) < 0.5 + edge
    ret = np.where(right, mom, -mom) * sigma * np.abs(rng.normal(0, 1, n))
    df["target_time"] = idx + pd.Timedelta(hours=4)
    df["close"], df["close_future"] = 2000.0, 2000.0 * (1 + ret)
    df["future_return"], df["move_abs"] = ret, np.abs(ret)
    return df


def run_world(tmp_path: Path, samples: pd.DataFrame) -> dict:
    times = samples.index.union(pd.DatetimeIndex(samples["target_time"]))
    spread = pd.Series(2e-4, index=times[times < pd.Timestamp("2025-07-01", tz="UTC")])
    return exp.run(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        report_dir=tmp_path,
        loader=lambda: (samples, {"feature_columns": FEATURES, "holdout_start": "2025-07-01"}),
        spread_loader=lambda: spread,
        clf_params={"num_leaves": 7, "n_estimators": 30},
        reg_params={"num_leaves": 7, "n_estimators": 30},
        n_random=60,
    )


def test_predictions_hors_echantillon_et_coffre_fort() -> None:
    train, test = split_train_test(world(0.0))
    params = {"num_leaves": 7, "n_estimators": 10}
    out = exp.fit_predict_magnitude(train, test, FEATURES, params, params)
    assert out["p_notable"].between(0, 1).all() and (out["pred_move"] > 0).all()
    with pytest.raises(ValueError, match="chevauche"):
        exp.fit_predict_magnitude(test, train, FEATURES, params, params)
    late = world(0.0, end="2025-09-01")
    with pytest.raises(HoldoutLeakError):
        exp.fit_predict_magnitude(late, late, FEATURES, params, params)


def test_sans_information_directionnelle_pas_d_avantage(tmp_path: Path) -> None:
    s = run_world(tmp_path, world(edge=0.0, seed=1))
    assert s["exploitable"] is False
    assert "NON, pas d'avantage exploitable" in (tmp_path / "phase3.md").read_text()


def test_avec_vraie_regle_gagnante_avantage_detecte(tmp_path: Path) -> None:
    s = run_world(tmp_path, world(edge=0.12, seed=2))
    assert s["exploitable"] is True
    assert s["verdict"]["tests"]["momentum_24h — (a) filtre"]["pass"]
