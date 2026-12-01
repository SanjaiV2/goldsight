"""Tests du nettoyage des bougies."""

from __future__ import annotations

import pandas as pd

from goldsight.data.cleaning import clean_bars


def test_retire_bougies_plates_et_invalides(gold_bars: pd.DataFrame) -> None:
    bars = gold_bars.copy()
    p = bars["close"].iloc[3]
    bars.iloc[3, :4] = [p, p, p, p]  # plate (cotation fantôme)
    bars.iloc[5, bars.columns.get_loc("high")] = bars["low"].iloc[5] - 1  # incohérente
    bars.iloc[7, bars.columns.get_loc("close")] = float("nan")
    out, rep = clean_bars(bars)
    assert rep.n_flat == 1 and rep.n_invalid == 2 and rep.n_removed == 3
    assert len(out) == len(bars) - 3
    assert bars.index[3] not in out.index


def test_ne_modifie_pas_l_entree(gold_bars: pd.DataFrame) -> None:
    before = gold_bars.copy()
    clean_bars(gold_bars)
    pd.testing.assert_frame_equal(gold_bars, before)


def test_donnees_propres_inchangees(gold_bars: pd.DataFrame) -> None:
    out, rep = clean_bars(gold_bars)
    assert rep.n_removed == 0
    pd.testing.assert_frame_equal(out, gold_bars)
