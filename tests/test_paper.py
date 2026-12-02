"""Tests du trading papier : règle, frais, une position à la fois, résolution, garde-fous,
verdict verrouillé, comparaison à l'aléatoire, API, et non-régression du radar."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from goldsight.dataset import build_samples
from goldsight.paper import journal as pj
from goldsight.paper.report import write_report
from goldsight.paper.rules import (
    SIZE_CLIP,
    PaperConfig,
    direction_from,
    position_size,
    trade_cost,
    trend_return,
)
from goldsight.paper.service import PaperService
from goldsight.paper.sizer import VolSizer, train_sizer
from goldsight.radar import journal as jr
from goldsight.radar.api import RadarService, create_app
from goldsight.radar.live import take_snapshot
from goldsight.radar.model import RadarModel, train_radar
from goldsight.split import HoldoutLeakError
from tests.conftest import gold_week_index, make_ohlc
from tests.test_radar import Clock, FakeProvider

NOW = datetime(2027, 1, 12, 10, 30, tzinfo=UTC)  # mardi ; dernière bougie close : 09 h
ALWAYS = PaperConfig(threshold=0.01)  # filtre toujours passé : teste la mécanique
NEVER = PaperConfig(threshold=0.99)


@pytest.fixture(scope="module")
def dev() -> pd.DataFrame:
    return build_samples(make_ohlc(gold_week_index("2022-07-03 23:00", "2025-06-27 21:00"), seed=5))


@pytest.fixture(scope="module")
def radar_model(dev: pd.DataFrame) -> RadarModel:
    return train_radar(dev, params={"num_leaves": 7, "n_estimators": 20}, val_years=(2024, 2025))


@pytest.fixture(scope="module")
def sizer(dev: pd.DataFrame) -> VolSizer:
    return train_sizer(dev, params={"num_leaves": 7, "n_estimators": 20}, val_years=(2024, 2025))


@pytest.fixture
def live_bars() -> pd.DataFrame:
    return make_ohlc(gold_week_index("2026-11-01 23:00", "2027-01-29 21:00"), seed=9)


@pytest.fixture
def paper(radar_model: RadarModel, sizer: VolSizer, live_bars: pd.DataFrame) -> PaperService:
    return PaperService(
        model=radar_model,
        provider=FakeProvider(live_bars),
        sessions=jr.make_session_factory("sqlite://"),
        default_config=PaperConfig(),
        sizer=sizer,
        clock=Clock(NOW),
    )


def _decisions(p: PaperService) -> pd.DataFrame:
    with p.sessions() as s:
        cur = pj.current_session(s)
        return pj.decisions_frame(s, cur.id) if cur else pd.DataFrame()


# ------------------------------------------------------------------ règle et frais


def test_configuration_validee() -> None:
    assert PaperConfig().threshold == 0.60 and PaperConfig().lookback == 24
    assert PaperConfig().spread_bps == pytest.approx(1.96)  # médiane mesurée en phase 3
    for bad in ({"threshold": 1.0}, {"lookback": 0}, {"sizing": "martingale"}, {"swap_bps": -1}):
        with pytest.raises(ValueError):
            PaperConfig(**bad)


def test_config_depuis_l_environnement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPER_THRESHOLD", "0.7")
    monkeypatch.setenv("PAPER_LOOKBACK", "12")
    monkeypatch.setenv("PAPER_SIZING", "vol_inverse")
    cfg = PaperConfig.from_env()
    assert (cfg.threshold, cfg.lookback, cfg.sizing) == (0.7, 12, "vol_inverse")


def test_tendance_et_sens() -> None:
    closes = pd.Series([100.0, 101, 99, 102, 103])
    assert trend_return(closes, 4) == pytest.approx(np.log(103 / 100))
    assert trend_return(closes, 5) is None  # historique trop court
    assert direction_from(0.01) == 1 and direction_from(-0.01) == -1
    assert direction_from(0.0) == 0 and direction_from(None) == 0


def test_taille_de_position() -> None:
    assert position_size("fixe", None, None) == 1.0
    assert position_size("vol_inverse", 0.002, 0.001) == pytest.approx(0.5)
    assert position_size("vol_proportionnelle", 0.002, 0.001) == pytest.approx(2.0)
    assert position_size("vol_inverse", 1.0, 0.001) == SIZE_CLIP[0]  # bornée
    with pytest.raises(ValueError):
        position_size("vol_inverse", None, 0.001)


def test_frais_spread_et_swap_au_rollover() -> None:
    matin = pd.Timestamp("2027-01-12 08:00", tz="UTC")  # sortie 13 h UTC : pas de rollover
    assert trade_cost(matin, 1.96, 1.5) == pytest.approx(1.96e-4)
    # mardi 18 h UTC → sortie 23 h UTC ; rollover 17 h NY = 22 h UTC (hiver) franchi
    soir = pd.Timestamp("2027-01-12 18:00", tz="UTC")
    assert trade_cost(soir, 1.96, 1.5) == pytest.approx((1.96 + 1.5) * 1e-4)
    mercredi = pd.Timestamp("2027-01-13 18:00", tz="UTC")  # swap triple
    assert trade_cost(mercredi, 1.96, 1.5) == pytest.approx((1.96 + 4.5) * 1e-4)
    assert trade_cost(soir, 1.96, 0.0) == pytest.approx(1.96e-4)


# ------------------------------------------------------------------ décisions


def test_pas_de_decision_sans_session(paper: PaperService) -> None:
    assert paper.decide_now() is None
    assert _decisions(paper).empty


def test_decision_suit_la_regle(paper: PaperService, live_bars: pd.DataFrame) -> None:
    paper.start(ALWAYS)
    d = paper.decide_now()
    assert d is not None and d.taken and d.skip_reason is None
    bars = live_bars[live_bars.index <= pd.Timestamp("2027-01-12 09:00", tz="UTC")]["close"]
    expected = np.sign(np.log(bars.iloc[-1] / bars.iloc[-25]))
    assert d.direction == expected
    assert d.price_entry == pytest.approx(bars.iloc[-1])
    assert d.size == 1.0 and d.cost == pytest.approx(1.96e-4)
    snap = take_snapshot(paper.provider, NOW)
    p = paper.model.predict(snap.features)["p_notable"][0]
    assert d.p_notable == pytest.approx(p)  # même probabilité que le radar
    assert paper.decide_now().id == d.id  # une seule ligne par bougie
    assert len(_decisions(paper)) == 1


def test_filtre_sous_le_seuil(paper: PaperService) -> None:
    paper.start(NEVER)
    d = paper.decide_now()
    assert d is not None and not d.taken and d.skip_reason == pj.SKIP_FILTER


def test_une_position_a_la_fois(paper: PaperService) -> None:
    paper.start(ALWAYS)
    for h in range(6):
        paper.clock.t = NOW + timedelta(hours=h)
        paper.decide_now()
    df = _decisions(paper)
    assert len(df) == 6
    # 09 h pris ; 10-12 h bloqués (cible 13 h) ; 13 h pris (T' ≥ cible) ; 14 h bloqué
    assert df["taken"].tolist() == [True, False, False, False, True, False]
    assert set(df.loc[~df["taken"], "skip_reason"]) == {pj.SKIP_OPEN}


def test_garde_fous_tardif_coffre_fort_et_hors_session(paper: PaperService) -> None:
    paper.start(ALWAYS)
    snap = take_snapshot(paper.provider, NOW)
    late = snap.__class__(
        snap.bar_time.to_pydatetime() + timedelta(hours=2, minutes=1),
        True,
        snap.bar_time,
        snap.price,
        snap.features,
        snap.bars,
    )
    with paper.sessions() as s:
        cur = pj.current_session(s)
        with pytest.raises(pj.PaperError, match="tardive"):
            pj.record_decision(s, cur, late, 0.9)
        old = take_snapshot(paper.provider, datetime(2026, 11, 24, 10, 30, tzinfo=UTC))
        with pytest.raises(pj.PaperError, match="Hors de la session"):
            pj.record_decision(s, cur, old, 0.9)
    # samedi : marché fermé, pas de décision
    paper.clock.t = datetime(2027, 1, 16, 12, tzinfo=UTC)
    assert paper.decide_now() is None
    # après les 7 jours : plus de décision
    paper.clock.t = NOW + timedelta(days=7, hours=1)
    assert paper.decide_now() is None


def test_jamais_de_decision_sur_le_coffre_fort(paper: PaperService) -> None:
    paper.clock.t = datetime(2026, 11, 24, 10, 30, tzinfo=UTC)  # avant le direct
    paper.start(ALWAYS)
    with pytest.raises(pj.PaperError, match="coffre-fort"):
        paper.decide_now()
    assert _decisions(paper).empty


def test_session_unique_et_taille_vol_sans_modele(
    radar_model: RadarModel, live_bars: pd.DataFrame
) -> None:
    p = PaperService(
        radar_model,
        FakeProvider(live_bars),
        jr.make_session_factory("sqlite://"),
        PaperConfig(),
        sizer=None,
        clock=Clock(NOW),
    )
    with pytest.raises(pj.PaperError, match="volatilité"):
        p.start(PaperConfig(sizing="vol_inverse"))
    p.start(PaperConfig())
    with pytest.raises(pj.PaperError, match="déjà en cours"):
        p.start(PaperConfig())


def test_taille_selon_la_volatilite_predite(paper: PaperService, sizer: VolSizer) -> None:
    paper.start(PaperConfig(threshold=0.01, sizing="vol_inverse"))
    d = paper.decide_now()
    snap = take_snapshot(paper.provider, NOW)
    pred = float(sizer.predict_move(snap.features)[0])
    assert d.pred_move == pytest.approx(pred)
    assert d.size == pytest.approx(np.clip(sizer.reference / pred, *SIZE_CLIP))


def test_sizer_refuse_le_coffre_fort() -> None:
    bars = make_ohlc(gold_week_index("2024-07-01 23:00", "2025-09-26 21:00"))
    with pytest.raises(HoldoutLeakError):
        train_sizer(build_samples(bars), params={"n_estimators": 5}, val_years=(2025,))


# ------------------------------------------------------------------ résolution


def test_resolution_brut_et_net(paper: PaperService, live_bars: pd.DataFrame) -> None:
    paper.start(ALWAYS)
    d = paper.decide_now()
    with paper.sessions() as s:
        assert pj.resolve_pending(s, paper.provider, NOW + timedelta(hours=3)) == 0
        assert pj.resolve_pending(s, paper.provider, datetime(2027, 1, 12, 14, 3, tzinfo=UTC)) == 1
    row = _decisions(paper).iloc[0]
    exit_ = live_bars.loc[pd.Timestamp("2027-01-12 13:00", tz="UTC"), "close"]
    gross = d.direction * (exit_ / d.price_entry - 1)
    assert row["status"] == pj.RESOLUE and row["price_exit"] == pytest.approx(exit_)
    assert row["pnl_gross"] == pytest.approx(gross)
    assert row["pnl_net"] == pytest.approx(gross - 1.96e-4)


def test_cible_absente_non_comptee(paper: PaperService) -> None:
    paper.start(ALWAYS)
    paper.clock.t = datetime(2027, 1, 12, 19, 10, tzinfo=UTC)  # cible 22 h : pause quotidienne
    paper.decide_now()
    with paper.sessions() as s:
        assert pj.resolve_pending(s, paper.provider, datetime(2027, 1, 13, 6, tzinfo=UTC)) == 1
    assert _decisions(paper).iloc[0]["status"] == pj.NON_COMPTEE


# ------------------------------------------------------------------ verdict


def _run_week(p: PaperService) -> None:
    while p.clock.t < NOW + timedelta(days=7):
        p.hourly_cycle()
        p.clock.t += timedelta(hours=1)
    p.clock.t = NOW + timedelta(days=7, hours=1)
    p.hourly_cycle()


def test_verdict_verrouille_puis_honnete(paper: PaperService, tmp_path: Path) -> None:
    paper.start(PaperConfig(threshold=0.3))
    paper.clock.t = NOW + timedelta(days=3)
    with paper.sessions() as s, pytest.raises(pj.VerdictLockedError):
        pj.verdict(s, paper.clock.t)
    paper.clock.t = NOW
    _run_week(paper)
    with paper.sessions() as s:
        v = pj.verdict(s, paper.clock.t, n_sims=300)
    df = _decisions(paper)
    trades = df[df["taken"] & (df["status"] == pj.RESOLUE)]
    assert v["n_trades"] == len(trades) > 10
    assert v["total_net_pct"] == pytest.approx(trades["pnl_net"].sum() * 100)
    assert v["total_gross_pct"] - v["total_net_pct"] == pytest.approx(
        (trades["cost"] * trades["size"]).sum() * 100
    )
    assert v["hit_rate_net"] == pytest.approx((trades["pnl_net"] > 0).mean())
    assert 0 <= v["random_percentile"] <= 1
    eps = 1e-9
    assert v["random_q05_pct"] - eps <= v["random_mean_pct"] <= v["random_q95_pct"] + eps
    assert v["checks"]["P1_bat_ne_rien_faire"] == (v["total_net_pct"] > 0)
    assert v["checks"]["P4_au_moins_30_trades"] == (v["n_trades"] >= 30)
    assert v["verdict"] in {"favorable", "non", "insuffisant"}
    if not v["checks"]["P4_au_moins_30_trades"]:
        assert v["verdict"] == "insuffisant"
    assert len(v["curves"]["net"]) == v["n_trades"]
    assert len(v["curves"]["random_median"]) == v["n_opportunities"]
    write_report(v, tmp_path / "paper.md")
    text = (tmp_path / "paper.md").read_text(encoding="utf-8")
    assert "Critères (déclarés avant le test)" in text and v["verdict"].upper() in text


def test_aleatoire_meme_nombre_de_trades() -> None:
    opp = np.array([1.0, -1.0, 2.0, 0.5, -0.5])
    totals, curves = pj.random_curves(opp, 2, n_sims=500, seed=1)
    assert curves.shape == (500, 5)
    # chaque simulation prend exactement 2 trades : total = somme de 2 opportunités distinctes
    pairs = {round(opp[i] + opp[j], 6) for i in range(5) for j in range(i + 1, 5)}
    assert {round(t, 6) for t in totals} <= pairs
    assert np.allclose(curves[:, -1], totals)


def test_opportunites_sans_chevauchement() -> None:
    idx = pd.date_range("2027-01-12 08:00", periods=6, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "direction": [1, 1, -1, 0, 1, 1],
            "status": [pj.RESOLUE] * 6,
            "target_time": idx + pd.Timedelta(hours=4),
            "pnl_net": np.arange(6.0),
        },
        index=idx,
    )
    o = pj.opportunities(df)
    assert list(o.index) == [idx[0], idx[4]]  # 08 h puis la première bougie ≥ 12 h


# ------------------------------------------------------------------ API et radar intact


def test_api_trading_papier(paper: PaperService, radar_model: RadarModel) -> None:
    radar = RadarService(
        model=radar_model, provider=paper.provider, sessions=paper.sessions, clock=paper.clock
    )
    client = TestClient(
        create_app(radar, start_scheduler=False, frontend_dist=Path("/nonexistent"), paper=paper)
    )
    st = client.get("/api/paper/session").json()
    assert st["started_at"] is None and st["default_config"]["threshold"] == 0.6
    assert "SIMULÉES" in st["disclaimer"]
    r = client.post("/api/paper/start", json={"threshold": 0.3, "lookback": 12})
    assert r.status_code == 200, r.text
    assert r.json()["config"]["lookback"] == 12 and r.json()["locked"]
    assert client.post("/api/paper/start").status_code == 409
    assert client.get("/api/paper/verdict").status_code == 423
    for _ in range(30):
        paper.clock.t += timedelta(hours=1)
        paper.hourly_cycle()
    trades = client.get("/api/paper/trades").json()
    resolved = [t for t in trades if t["status"] == pj.RESOLUE]
    assert resolved and trades[0]["bar_time"] >= trades[-1]["bar_time"]  # récent d'abord
    assert resolved[0]["cum_net_pct"] == pytest.approx(
        sum(t["pnl_net_bps"] for t in resolved) / 100
    )
    # le radar continue de fonctionner, son journal n'est pas touché par le trading papier
    assert client.get("/api/radar").status_code == 200
    assert client.get("/api/test").json()["running"] is False
    with paper.sessions() as s:
        assert len(jr.list_predictions(s)) == 1


def test_radar_sans_trading_papier(paper: PaperService, radar_model: RadarModel) -> None:
    radar = RadarService(
        model=radar_model, provider=paper.provider, sessions=paper.sessions, clock=paper.clock
    )
    client = TestClient(
        create_app(radar, start_scheduler=False, frontend_dist=Path("/nonexistent"), paper=None)
    )
    assert client.get("/api/radar").status_code == 200
    assert client.get("/api/paper/session").status_code == 404
