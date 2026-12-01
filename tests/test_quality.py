"""Tests du contrôle qualité (UTC, continuité, cohérence OHLC)."""

from __future__ import annotations

import pandas as pd

from goldsight.data.quality import check_quality, classify_gap


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def test_semaine_normale_valide_sans_trou_suspect(gold_bars: pd.DataFrame) -> None:
    rep = check_quality(gold_bars)
    assert rep.is_structurally_valid
    kinds = rep.gaps_by_kind()
    assert kinds["weekend"] == 1  # entre les deux semaines
    assert kinds["daily_break"] == 8  # lundi→jeudi, deux semaines
    assert kinds["other"] == 0


def test_classification_weekend() -> None:
    # vendredi 21 h → dimanche 23 h
    assert classify_gap(ts("2025-01-10 21:00"), ts("2025-01-12 23:00")).kind == "weekend"


def test_classification_pause_quotidienne() -> None:
    gap = classify_gap(ts("2025-01-07 21:00"), ts("2025-01-07 23:00"))
    assert gap.kind == "daily_break"
    assert gap.missing_bars == 1


def test_trou_en_pleine_seance_signale_comme_autre() -> None:
    # mardi 10 h → mardi 14 h : 3 bougies manquantes en pleine séance européenne
    gap = classify_gap(ts("2025-01-07 10:00"), ts("2025-01-07 14:00"))
    assert gap.kind == "other"
    assert gap.missing_bars == 3


def test_trou_interne_detecte(gold_bars: pd.DataFrame) -> None:
    holed = gold_bars.drop(gold_bars.index[30:33])
    rep = check_quality(holed)
    assert rep.gaps_by_kind()["other"] == 1
    assert rep.is_structurally_valid  # un trou ne bloque pas, il est signalé


def test_index_non_utc_invalide(gold_bars: pd.DataFrame) -> None:
    paris = gold_bars.tz_convert("Europe/Paris")
    rep = check_quality(paris)
    assert not rep.is_utc
    assert not rep.is_structurally_valid


def test_bougie_non_alignee_sur_heure(gold_bars: pd.DataFrame) -> None:
    shifted = gold_bars.copy()
    shifted.index = shifted.index.where(
        shifted.index != shifted.index[5], shifted.index[5] + pd.Timedelta(minutes=30)
    )
    assert check_quality(shifted).n_misaligned == 1


def test_ohlc_incoherent_nan_et_doublon(gold_bars: pd.DataFrame) -> None:
    bad = gold_bars.copy()
    bad.iloc[3, bad.columns.get_loc("high")] = bad["low"].iloc[3] - 1  # high < low
    bad.iloc[7, bad.columns.get_loc("close")] = float("nan")
    bad = pd.concat([bad, bad.iloc[[10]]]).sort_index()
    rep = check_quality(bad)
    assert rep.n_ohlc_inconsistent >= 1
    assert rep.n_nan == 1
    assert rep.n_duplicates == 1
    assert not rep.is_structurally_valid


def test_best_lag_detecte_un_decalage_de_fuseau(gold_bars: pd.DataFrame) -> None:
    from goldsight.data.quality import best_lag_hours

    assert best_lag_hours(gold_bars, gold_bars) == 0
    # même série, mais horodatée 5 h trop tôt (heure de New York prise pour de l'UTC)
    wrong = gold_bars.copy()
    wrong.index = wrong.index - pd.Timedelta(hours=5)
    assert best_lag_hours(gold_bars, wrong) == 5
