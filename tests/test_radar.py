"""Tests du radar : direct, journal, résolution automatique, test 7 jours, API."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from goldsight.dataset import build_samples
from goldsight.radar import journal as jr
from goldsight.radar.api import DISCLAIMER, RadarService, create_app
from goldsight.radar.live import complete_bars, take_snapshot
from goldsight.radar.model import RadarModel, load_model, train_radar
from goldsight.split import HoldoutLeakError
from tests.conftest import gold_week_index, make_ohlc

NOW = datetime(2027, 1, 12, 10, 30, tzinfo=UTC)  # mardi, séance européenne


class FakeProvider:
    """Ne « connaît » que les bougies ouvertes avant l'instant demandé (pas de futur)."""

    def __init__(self, bars: pd.DataFrame) -> None:
        self.bars = bars

    def get_bars(self, start: datetime, end: datetime) -> pd.DataFrame:
        return self.bars[(self.bars.index >= start) & (self.bars.index < end)]


class Clock:
    def __init__(self, t: datetime) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t


@pytest.fixture(scope="module")
def radar_model() -> RadarModel:
    bars = make_ohlc(gold_week_index("2022-07-03 23:00", "2025-06-27 21:00"), seed=5)
    dev = build_samples(bars)
    return train_radar(dev, params={"num_leaves": 7, "n_estimators": 20}, val_years=(2024, 2025))


@pytest.fixture
def live_bars() -> pd.DataFrame:
    return make_ohlc(gold_week_index("2026-11-01 23:00", "2027-01-29 21:00"), seed=9)


@pytest.fixture
def service(radar_model: RadarModel, live_bars: pd.DataFrame) -> RadarService:
    return RadarService(
        model=radar_model,
        provider=FakeProvider(live_bars),
        sessions=jr.make_session_factory("sqlite://"),
        clock=Clock(NOW),
    )


# ------------------------------------------------------------------ modèle


def test_modele_de_production(radar_model: RadarModel, tmp_path: Path) -> None:
    assert len(radar_model.features) == 18
    assert {"rv_12", "seas_next4", "hour_utc"} <= set(radar_model.features)
    v = radar_model.validation
    assert v["calibration_retenue"] in {"platt", "aucune (sortie brute calibrée)"}
    if radar_model.platt is None:  # règle : Platt seulement s'il améliore l'ECE hors échantillon
        assert v["calibre"]["ece"] >= v["brut"]["ece"]
    path = radar_model.save(tmp_path / "m.joblib")
    assert load_model(path).version == radar_model.version


def test_modele_refuse_le_coffre_fort() -> None:
    bars = make_ohlc(gold_week_index("2024-07-01 23:00", "2025-09-26 21:00"))
    with pytest.raises(HoldoutLeakError):
        train_radar(build_samples(bars), params={"n_estimators": 5}, val_years=(2025,))


# ------------------------------------------------------------------ direct


def test_seules_les_bougies_closes(live_bars: pd.DataFrame) -> None:
    done = complete_bars(live_bars, NOW)
    assert done.index.max() == pd.Timestamp("2027-01-12 09:00", tz="UTC")  # 10 h encore ouverte


def test_snapshot_et_marche_ferme(service: RadarService, radar_model: RadarModel) -> None:
    snap = take_snapshot(service.provider, NOW)
    assert snap.market_open and snap.bar_time == pd.Timestamp("2027-01-12 09:00", tz="UTC")
    assert not snap.features[radar_model.features].isna().any().any()
    samedi = datetime(2027, 1, 16, 12, tzinfo=UTC)
    assert not take_snapshot(service.provider, samedi).market_open


def test_prediction_journalisee_une_fois_par_bougie(service: RadarService) -> None:
    out = service.predict_now("affichage")
    assert out.market_open and 0 <= out.p_notable <= 1
    assert out.label == ("notable" if out.p_notable > 0.5 else "calme")
    again = service.predict_now("auto")
    assert again.journal_id == out.journal_id
    with service.sessions() as s:
        rows = jr.list_predictions(s)
    assert len(rows) == 1 and rows[0].source == "affichage"
    assert rows[0].target_time == datetime(2027, 1, 12, 13, 0)  # T + 4 h (UTC naïf en base)


def test_pas_de_prediction_retroactive_ni_avant_le_direct(service: RadarService) -> None:
    snap = take_snapshot(service.provider, NOW)
    late = snap.__class__(
        NOW + timedelta(hours=5), True, snap.bar_time, snap.price, snap.features, snap.bars
    )
    probs = {"p_notable": 0.6, "p_persistence": 0.5, "p_persistence_hour": 0.5}
    with service.sessions() as s, pytest.raises(jr.JournalError, match="rétroactive"):
        jr.record_prediction(s, late, probs, 0.0016, "v", "auto")
    old = take_snapshot(service.provider, datetime(2026, 11, 24, 10, 30, tzinfo=UTC))
    with service.sessions() as s, pytest.raises(jr.JournalError, match="coffre-fort"):
        jr.record_prediction(s, old, probs, 0.0016, "v", "auto")


# ------------------------------------------------------------------ résolution


def test_resolution_au_close_exact_de_t_plus_4h(
    service: RadarService, live_bars: pd.DataFrame
) -> None:
    out = service.predict_now("affichage")
    clock = service.clock
    with service.sessions() as s:
        clock.t = NOW + timedelta(hours=3)  # bougie 13 h pas encore close
        assert jr.resolve_pending(s, service.provider, clock.t) == 0
        clock.t = datetime(2027, 1, 12, 14, 3, tzinfo=UTC)
        assert jr.resolve_pending(s, service.provider, clock.t) == 1
        row = jr.list_predictions(s)[0]
    entry = live_bars.loc[pd.Timestamp("2027-01-12 09:00", tz="UTC"), "close"]
    exit_ = live_bars.loc[pd.Timestamp("2027-01-12 13:00", tz="UTC"), "close"]
    assert row.status == jr.RESOLUE and row.id == out.journal_id
    assert row.price_exit == pytest.approx(exit_)
    assert row.move_abs == pytest.approx(abs(exit_ / entry - 1))
    assert row.realized_notable == (row.move_abs > row.threshold)


def test_cible_absente_non_comptee(service: RadarService) -> None:
    # 18 h : la cible 22 h tombe dans la pause quotidienne → pas de bougie
    service.clock.t = datetime(2027, 1, 12, 19, 10, tzinfo=UTC)
    service.predict_now("auto")
    with service.sessions() as s:
        assert (
            jr.resolve_pending(s, service.provider, datetime(2027, 1, 12, 23, 30, tzinfo=UTC)) == 0
        )
        assert jr.resolve_pending(s, service.provider, datetime(2027, 1, 13, 6, 0, tzinfo=UTC)) == 1
        assert jr.list_predictions(s)[0].status == jr.NON_COMPTEE


# ------------------------------------------------------------------ test 7 jours et API


def test_compte_a_rebours_et_bilan_verrouille(service: RadarService) -> None:
    client = TestClient(
        create_app(service, start_scheduler=False, frontend_dist=Path("/nonexistent"))
    )
    clock = service.clock
    assert client.get("/api/test").json()["running"] is False
    t = client.post("/api/test/start").json()
    assert t["running"] and t["day"] == 1 and t["days_left"] == 7 and t["locked"]
    assert client.post("/api/test/start").status_code == 409

    # une prédiction par heure ouvrée pendant la semaine, résolue au fil de l'eau
    while clock.t < NOW + timedelta(days=7):
        client.get("/api/radar")
        with service.sessions() as s:
            jr.resolve_pending(s, service.provider, clock.t)
        if (
            clock.t.weekday() < 5
            and clock.t.hour == 10
            and clock.t.date() == (NOW + timedelta(days=3)).date()
        ):
            t = client.get("/api/test").json()
            assert t["day"] == 4 and t["days_left"] == 4
            assert client.get("/api/bilan").status_code == 423
        clock.t += timedelta(hours=1)

    clock.t = NOW + timedelta(days=7, hours=1)
    b = client.get("/api/bilan")
    assert b.status_code == 200
    body = b.json()
    assert body["n_resolved"] > 50
    assert 0 <= body["brier_model"] <= 1 and "brier_persistence" in body
    assert sum(c["n"] for c in body["calibration"]) == body["n_resolved"]
    cal = client.get("/api/calibration").json()
    assert cal["n"] == body["n_resolved"]


def test_api_radar_bougies_et_avertissement(service: RadarService) -> None:
    client = TestClient(
        create_app(service, start_scheduler=False, frontend_dist=Path("/nonexistent"))
    )
    r = client.get("/api/radar").json()
    assert r["disclaimer"] == DISCLAIMER and "direction" in r["disclaimer"]
    assert r["threshold_pct"] == pytest.approx(service.model.threshold * 100)
    candles = client.get("/api/bars?hours=48").json()
    assert len(candles) == 48 and candles[-1]["time"] == int(
        pd.Timestamp("2027-01-12 09:00", tz="UTC").timestamp()
    )
    assert len(client.get("/api/journal").json()) == 1
    service.clock.t = datetime(2027, 1, 16, 12, tzinfo=UTC)  # samedi
    closed = client.get("/api/radar").json()
    assert closed["market_open"] is False and closed["p_notable"] is None
    assert len(client.get("/api/journal").json()) == 1  # rien journalisé marché fermé


def test_cycle_horaire_auto(service: RadarService) -> None:
    service.hourly_cycle(auto_predict=True)
    service.clock.t = datetime(2027, 1, 12, 14, 3, tzinfo=UTC)
    service.hourly_cycle(auto_predict=True)
    with service.sessions() as s:
        rows = jr.list_predictions(s)
    assert {r.source for r in rows} == {"auto"}
    assert any(r.status == jr.RESOLUE for r in rows)
    assert np.isclose(rows[-1].threshold, service.model.threshold)
