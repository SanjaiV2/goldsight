"""Tests du stockage brut : aller-retour fidèle et immutabilité."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from goldsight.data.storage import load_raw, save_raw

START, END = datetime(2025, 1, 5, tzinfo=UTC), datetime(2025, 1, 18, tzinfo=UTC)


def test_aller_retour_parquet(tmp_path: Path, gold_bars: pd.DataFrame) -> None:
    path = save_raw(gold_bars, "test", START, END, raw_dir=tmp_path)
    df, meta = load_raw(path)
    pd.testing.assert_frame_equal(df, gold_bars, check_freq=False)
    assert str(df.index.tz) == "UTC"
    assert meta["source"] == "test"
    assert meta["timezone"] == "UTC"


def test_brut_jamais_ecrase(tmp_path: Path, gold_bars: pd.DataFrame) -> None:
    save_raw(gold_bars, "test", START, END, raw_dir=tmp_path)
    with pytest.raises(FileExistsError):
        save_raw(gold_bars, "test", START, END, raw_dir=tmp_path)
