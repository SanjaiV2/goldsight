"""Cohérence des labels : cible par horodatage exact, abandon si absente, seuils."""

from __future__ import annotations

import pandas as pd
import pytest

from goldsight.features.labels import classify_return, make_labels

H4 = pd.Timedelta(hours=4)


def test_cible_exactement_t_plus_4h(gold_bars: pd.DataFrame) -> None:
    labels = make_labels(gold_bars)
    assert len(labels) > 0
    assert ((labels["target_time"] - labels.index) == H4).all()
    # le close futur est bien celui de la bougie horodatée T+4 h
    expected = gold_bars["close"].loc[labels["target_time"]].to_numpy()
    assert (labels["close_future"].to_numpy() == expected).all()
    assert (labels["close"].to_numpy() == gold_bars["close"].loc[labels.index].to_numpy()).all()


def test_echantillon_abandonne_si_cible_absente(gold_bars: pd.DataFrame) -> None:
    labels = make_labels(gold_bars)
    idx = set(gold_bars.index)
    for t in gold_bars.index:
        assert (t in labels.index) == (t + H4 in idx)
    # cas concrets : T+4 h tombe dans la pause de 22 h, ou dans le week-end
    assert pd.Timestamp("2025-01-07 18:00", tz="UTC") not in labels.index
    assert pd.Timestamp("2025-01-10 19:00", tz="UTC") not in labels.index  # vendredi soir
    assert pd.Timestamp("2025-01-07 10:00", tz="UTC") in labels.index


def test_jamais_par_decalage_de_lignes(gold_bars: pd.DataFrame) -> None:
    """Un trou au milieu de la séance : shift(-4) prendrait la mauvaise bougie."""
    holed = gold_bars.drop(pd.Timestamp("2025-01-07 12:00", tz="UTC"))
    labels = make_labels(holed)
    t = pd.Timestamp("2025-01-07 09:00", tz="UTC")
    assert labels.loc[t, "close_future"] == holed.loc[t + H4, "close"]
    assert labels.loc[t, "close_future"] != holed["close"].shift(-4).loc[t]
    assert pd.Timestamp("2025-01-07 08:00", tz="UTC") not in labels.index  # cible retirée


def test_rendement_et_classes(gold_bars: pd.DataFrame) -> None:
    thr = 0.001
    labels = make_labels(gold_bars, threshold=thr)
    r = labels["future_return"]
    assert r.to_numpy() == pytest.approx((labels["close_future"] / labels["close"] - 1).to_numpy())
    assert (labels.loc[r > thr, "label"] == "hausse").all()
    assert (labels.loc[r < -thr, "label"] == "baisse").all()
    assert (labels.loc[r.abs() <= thr, "label"] == "neutre").all()
    codes = labels["label"].map({"baisse": -1, "neutre": 0, "hausse": 1}).astype("int8")
    assert (labels["label_code"] == codes).all()


def test_bornes_du_seuil_sont_neutres() -> None:
    r = pd.Series([0.002, -0.002, 0.0020001, -0.0020001, 0.0])
    assert list(classify_return(r, 0.002)) == ["neutre", "neutre", "hausse", "baisse", "neutre"]


def test_seuil_configurable(gold_bars: pd.DataFrame) -> None:
    petit = make_labels(gold_bars, threshold=0.0)
    grand = make_labels(gold_bars, threshold=1.0)
    assert (grand["label"] == "neutre").all()
    assert (petit["label"] == "neutre").sum() <= 1  # seul un rendement exactement nul
    with pytest.raises(ValueError):
        classify_return(pd.Series([0.01]), -0.1)


def test_horizon_configurable(gold_bars: pd.DataFrame) -> None:
    labels = make_labels(gold_bars, horizon_hours=1)
    assert ((labels["target_time"] - labels.index) == pd.Timedelta(hours=1)).all()


def test_refuse_index_non_trie(gold_bars: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        make_labels(gold_bars.iloc[::-1])


def test_ampleur_du_mouvement(gold_bars: pd.DataFrame) -> None:
    labels = make_labels(gold_bars)
    assert (labels["move_abs"] == labels["future_return"].abs()).all()
    assert (labels["move_abs"] >= 0).all()
