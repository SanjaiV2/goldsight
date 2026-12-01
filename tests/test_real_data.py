"""Vérifications sur les vraies données locales (ignorées si le brut est absent, ex. en CI)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from goldsight.config import HOLDOUT_START, RAW_DIR
from goldsight.data.cleaning import clean_bars
from goldsight.data.storage import load_raw
from goldsight.dataset import build_samples
from goldsight.features.indicators import build_features
from goldsight.features.leakage import find_leaky_features
from goldsight.split import assert_no_holdout, split_dev_holdout

RAW_FILES = sorted(RAW_DIR.glob("dukascopy_xauusd_h1_*.parquet"))
pytestmark = pytest.mark.skipif(not RAW_FILES, reason="aucun brut Dukascopy local")


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    raw, _ = load_raw(RAW_FILES[-1])
    return clean_bars(raw)[0]


def test_pas_de_fuite_sur_extrait_reel(bars: pd.DataFrame) -> None:
    extrait = bars.loc["2020-03-01":"2020-05-31"]  # période agitée (COVID), avec fériés
    rng = np.random.default_rng(0)
    positions = sorted(set(rng.integers(0, len(extrait), 30).tolist()) | {len(extrait) - 1})
    assert find_leaky_features(build_features, extrait, positions) == set()


def test_dev_reel_hors_coffre_fort(bars: pd.DataFrame) -> None:
    dev, holdout = split_dev_holdout(build_samples(bars.loc[:"2025-09-30"]))
    assert_no_holdout(dev)
    assert holdout.index.min() >= pd.Timestamp(HOLDOUT_START, tz="UTC")
