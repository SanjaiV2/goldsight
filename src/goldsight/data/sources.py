"""Sources de données gold H1.

Chaque source renvoie un DataFrame au **schéma standard** (voir `config.py`) :
- index `timestamp` tz-aware en UTC = heure d'**ouverture** de la bougie ;
- colonnes `open, high, low, close, volume` en float64 ;
- trié, sans doublon.

Sources :
- `yfinance` (GC=F) : **contrat future COMEX**, pas le spot XAU/USD. Historique H1 limité
  à ~730 jours. Sert uniquement à tester le pipeline rapidement.
- `dukascopy` (XAU/USD spot, côté BID) : historique long, c'est la source de référence.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import pandas as pd

from goldsight.config import INDEX_NAME, OHLCV_COLUMNS

logger = logging.getLogger(__name__)


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    """Met un DataFrame OHLCV au schéma standard du projet (UTC, float64, trié, unique).

    Lève une erreur si l'index n'a pas de fuseau : on refuse de *deviner* le fuseau,
    c'est une source classique de décalage silencieux (donc de fuite du futur).
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("L'index doit être un DatetimeIndex.")
    if df.index.tz is None:
        raise ValueError("Index sans fuseau horaire : impossible de garantir l'UTC.")

    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]
    missing = [c for c in OHLCV_COLUMNS if c not in out.columns]
    if "volume" in missing:  # certaines sources n'ont pas de volume
        out["volume"] = float("nan")
        missing.remove("volume")
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    out = out[list(OHLCV_COLUMNS)].astype("float64")
    out.index = out.index.tz_convert("UTC")
    out.index.name = INDEX_NAME
    out = out.sort_index()
    # En cas de doublon d'horodatage on garde la dernière version publiée par la source.
    out = out[~out.index.duplicated(keep="last")]
    return out


def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


# --------------------------------------------------------------------------- yfinance


def fetch_yfinance(start: datetime, end: datetime, ticker: str = "GC=F") -> pd.DataFrame:
    """Télécharge des bougies H1 via yfinance (par défaut le future gold GC=F).

    Attention : Yahoo ne fournit l'intraday 1 h que sur ~730 jours glissants.
    """
    import yfinance as yf

    start, end = _as_utc(start), _as_utc(end)
    raw = yf.Ticker(ticker).history(
        start=start, end=end, interval="1h", auto_adjust=False, actions=False
    )
    if raw.empty:
        raise RuntimeError(f"yfinance n'a renvoyé aucune donnée pour {ticker} ({start} → {end}).")
    return standardize(raw)


# --------------------------------------------------------------------------- Dukascopy


def fetch_dukascopy(
    start: datetime,
    end: datetime,
    offer_side: str = "bid",
    chunk_days: int = 90,
) -> pd.DataFrame:
    """Télécharge XAU/USD H1 depuis Dukascopy, par tranches (reprise plus simple si erreur).

    `offer_side` : "bid" (convention des graphiques broker) ou "ask".
    """
    import dukascopy_python as dk
    from dukascopy_python.instruments import I_XAU_USD

    side = {"bid": dk.OfferSide.BID, "ask": dk.OfferSide.ASK}[offer_side]
    start, end = _as_utc(start), _as_utc(end)

    frames: list[pd.DataFrame] = []
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + timedelta(days=chunk_days), end)
        logger.info("Dukascopy XAU/USD %s → %s", cursor.date(), chunk_end.date())
        candles = dk.fetch_candles(
            I_XAU_USD, 1, dk.TimeUnit.HOUR, side, start=cursor, end=chunk_end
        )
        chunk = dk.to_dataframe(candles)
        if not chunk.empty:
            frames.append(chunk)
        cursor = chunk_end

    if not frames:
        raise RuntimeError(f"Dukascopy n'a renvoyé aucune donnée ({start} → {end}).")
    df = standardize(pd.concat(frames))
    # Les bornes de tranche peuvent déborder : on recoupe sur [start, end[.
    return df[(df.index >= start) & (df.index < end)]


SOURCES = {
    "yfinance": fetch_yfinance,
    "dukascopy": fetch_dukascopy,
}
