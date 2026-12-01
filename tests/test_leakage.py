"""Tests ANTI-FUITE DU FUTUR (obligatoires, CLAUDE.md §4.3).

Si l'un de ces tests échoue, une feature utilise une bougie postérieure à T : tout résultat
de modèle obtenu avec elle serait faux. Ne jamais désactiver ces tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from goldsight.data.cleaning import clean_bars
from goldsight.features.indicators import FEATURE_COLUMNS, build_features
from goldsight.features.labels import make_labels
from goldsight.features.leakage import find_leaky_features


def _positions(n: int, k: int = 25, seed: int = 0) -> list[int]:
    """Instants testés : début, fin, autour du préchauffage et au hasard."""
    rng = np.random.default_rng(seed)
    fixed = [0, 1, 13, 25, 199, 200, 201, n - 2, n - 1]
    return sorted({p for p in fixed if 0 <= p < n} | set(rng.integers(0, n, k).tolist()))


def test_aucune_feature_n_utilise_le_futur(long_gold_bars: pd.DataFrame) -> None:
    leaky = find_leaky_features(build_features, long_gold_bars, _positions(len(long_gold_bars)))
    assert leaky == set(), f"Features qui utilisent le futur : {sorted(leaky)}"


def test_le_detecteur_attrape_une_fuite_volontaire(long_gold_bars: pd.DataFrame) -> None:
    """Contre-épreuve : on vérifie que le détecteur échoue bien sur des features truquées.
    Un test anti-fuite qui ne détecterait rien ne prouverait rien."""

    def leaky_builder(bars: pd.DataFrame) -> pd.DataFrame:
        f = build_features(bars)
        f["fuite_shift"] = bars["close"].shift(-1)  # close de la bougie suivante
        f["fuite_centree"] = bars["close"].rolling(5, center=True).mean()  # fenêtre centrée
        f["fuite_globale"] = bars["close"] / bars["close"].mean()  # moyenne de TOUTE la série
        f["fuite_bfill"] = bars["close"].where(bars.index.hour == 12).bfill()  # remplissage arrière
        return f

    leaky = find_leaky_features(leaky_builder, long_gold_bars, _positions(len(long_gold_bars)))
    assert leaky == {"fuite_shift", "fuite_centree", "fuite_globale", "fuite_bfill"}


def test_features_sans_fuite_sur_donnees_avec_trous(long_gold_bars: pd.DataFrame) -> None:
    """Même vérification après retrait de bougies (trous comme ceux d'un férié)."""
    holed = long_gold_bars.drop(long_gold_bars.index[300:310])
    leaky = find_leaky_features(build_features, holed, _positions(len(holed), seed=1))
    assert leaky == set()


def test_nettoyage_causal(long_gold_bars: pd.DataFrame) -> None:
    """Le nettoyage ne décide du sort d'une bougie qu'à partir de cette bougie."""
    bars = long_gold_bars.copy()
    bars.iloc[50, bars.columns.get_loc("high")] = bars["low"].iloc[50]  # bougie plate
    bars.iloc[50, bars.columns.get_loc("open")] = bars["low"].iloc[50]
    bars.iloc[50, bars.columns.get_loc("close")] = bars["low"].iloc[50]
    full, _ = clean_bars(bars)
    head, _ = clean_bars(bars.iloc[:200])
    pd.testing.assert_frame_equal(full.iloc[: len(head)], head)


def test_aucune_colonne_de_label_parmi_les_features() -> None:
    interdites = {"target_time", "close_future", "future_return", "move_abs", "label", "label_code"}
    assert interdites.isdisjoint(FEATURE_COLUMNS)
    assert "close" not in FEATURE_COLUMNS  # pas de niveau de prix brut


def test_label_depend_du_futur_mais_pas_les_features(long_gold_bars: pd.DataFrame) -> None:
    """Témoin : le label, lui, DOIT changer si on change le futur (sinon le test serait vide)."""
    pos = 400
    labels = make_labels(long_gold_bars)
    t = long_gold_bars.index[pos]
    assert t in labels.index
    bumped = long_gold_bars.copy()
    bumped.iloc[pos + 1 :, :4] *= 1.10
    assert make_labels(bumped).loc[t, "close_future"] != pytest.approx(
        labels.loc[t, "close_future"]
    )
    pd.testing.assert_series_equal(
        build_features(bumped).iloc[pos], build_features(long_gold_bars).iloc[pos]
    )
