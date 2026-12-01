"""Tests des sources de données (hors-ligne : la bibliothèque Dukascopy est simulée)."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from goldsight.data import sources
from goldsight.data.sources import standardize
from tests.conftest import make_ohlc


def test_standardize_convertit_en_utc() -> None:
    idx = pd.date_range("2025-03-03 09:00", periods=5, freq="h", tz="America/New_York")
    raw = make_ohlc(idx).rename(columns=str.capitalize)  # style yfinance : "Open", "High"…
    out = standardize(raw)
    assert str(out.index.tz) == "UTC"
    assert out.index[0] == pd.Timestamp("2025-03-03 14:00", tz="UTC")  # 9 h NY = 14 h UTC (EST)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert (out.dtypes == "float64").all()


def test_standardize_refuse_index_sans_fuseau() -> None:
    raw = make_ohlc(pd.date_range("2025-01-06", periods=3, freq="h"))
    with pytest.raises(ValueError, match="fuseau"):
        standardize(raw)


def test_standardize_trie_et_deduplique() -> None:
    raw = make_ohlc(pd.date_range("2025-01-06", periods=4, freq="h", tz="UTC"))
    shuffled = pd.concat([raw.iloc[[2, 0, 3, 1]], raw.iloc[[1]]])
    out = standardize(shuffled)
    assert out.index.is_monotonic_increasing
    assert not out.index.duplicated().any()
    assert len(out) == 4


def test_standardize_volume_absent() -> None:
    raw = make_ohlc(pd.date_range("2025-01-06", periods=3, freq="h", tz="UTC")).drop(
        columns="volume"
    )
    assert standardize(raw)["volume"].isna().all()


def test_fetch_dukascopy_decoupe_et_recoupe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Le téléchargement est découpé en tranches et le résultat recoupé sur [start, end[."""
    import dukascopy_python as dk

    calls: list[tuple[datetime, datetime]] = []

    def fake_fetch(instrument, interval, time_unit, side, start, end):  # type: ignore[no-untyped-def]
        calls.append((start, end))
        # déborde volontairement d'une heure de chaque côté
        return make_ohlc(pd.date_range(start - pd.Timedelta(hours=1), end, freq="h"))

    monkeypatch.setattr(dk, "fetch_candles", fake_fetch)
    monkeypatch.setattr(dk, "to_dataframe", lambda df: df)

    start, end = datetime(2025, 1, 1, tzinfo=UTC), datetime(2025, 1, 25, tzinfo=UTC)
    out = sources.fetch_dukascopy(start, end, chunk_days=10)

    assert len(calls) == 3
    assert out.index.min() == pd.Timestamp(start)
    assert out.index.max() == pd.Timestamp(end) - pd.Timedelta(hours=1)
    assert not out.index.duplicated().any()
