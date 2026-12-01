"""Tests d'intégration réels contre les sources (désactivés par défaut).

Lancer avec : uv run pytest -m network
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from goldsight.data.quality import check_quality
from goldsight.data.sources import fetch_dukascopy, fetch_yfinance

pytestmark = pytest.mark.network


def test_yfinance_gc_f_h1() -> None:
    end = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    df = fetch_yfinance(end - timedelta(days=14), end)
    rep = check_quality(df)
    assert rep.n_bars > 100
    # Contrôles qui doivent toujours tenir, même pour une source de test :
    assert rep.is_utc and rep.is_sorted and rep.n_duplicates == 0, rep.summary()
    assert rep.n_nan == 0 and rep.n_ohlc_inconsistent == 0, rep.summary()
    # NB : on n'exige PAS l'alignement ni l'absence de trous. Yahoo perd des séances
    # (ex. Thanksgiving 2026) et produit des bougies à :30 les jours de séance courte.
    # C'est précisément pourquoi yfinance n'est qu'une source de test rapide.


def test_dukascopy_xauusd_h1() -> None:
    df = fetch_dukascopy(datetime(2025, 1, 6, tzinfo=UTC), datetime(2025, 1, 18, tzinfo=UTC))
    rep = check_quality(df)
    assert rep.is_structurally_valid, rep.summary()
    assert rep.gaps_by_kind()["other"] == 0, rep.summary()
    assert 2500 < df["close"].mean() < 3000  # ordre de grandeur du gold en janvier 2025


def test_horodatage_dukascopy_coherent_avec_yfinance() -> None:
    """Vérification croisée de l'UTC : deux sources indépendantes doivent bouger ensemble
    à la même heure (spot Dukascopy vs future COMEX GC=F)."""
    from goldsight.data.quality import best_lag_hours

    end = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(days=1)
    start = end - timedelta(days=30)
    duka = fetch_dukascopy(start, end)
    yf = fetch_yfinance(start, end)
    yf = yf[yf.index.minute == 0]  # on écarte les bougies à :30 des séances courtes
    assert best_lag_hours(duka, yf) == 0
