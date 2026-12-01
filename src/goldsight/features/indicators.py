"""Features techniques calculées pour chaque bougie H1, **sans jamais regarder le futur**.

Convention temporelle (importante) :
- l'index `T` est l'heure d'**ouverture** de la bougie ; ses valeurs OHLC sont connues à
  sa **clôture**, soit à T + 1 h. C'est le « moment de décision » ;
- une feature à la ligne T n'utilise que les bougies d'index <= T (vérifié par
  `tests/test_leakage.py`). Seules opérations autorisées : `shift(n)` avec n >= 0,
  `rolling`, `ewm(adjust=False)`, `diff`, et des calculs ligne à ligne.

Choix de conception :
- calcul maison (pandas pur) plutôt que pandas-ta : formules visibles et testables ;
- **aucun niveau de prix brut** en feature (close, valeur d'une MM…) : le gold est passé
  de ~1 050 $ à ~5 500 $ sur la période, un modèle apprendrait des niveaux qui ne se
  reproduiront pas. On n'utilise que des grandeurs relatives (rendements, écarts en %) ;
- les fenêtres sont comptées en **bougies** (pas en heures d'horloge) : `logret_24` est le
  rendement sur les 24 dernières bougies cotées. `gap_hours` indique au modèle qu'un trou
  (week-end, férié) précède la bougie ;
- aucune normalisation ici : toute statistique de mise à l'échelle sera apprise
  uniquement sur la partie entraînement (phase 2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RSI_PERIOD = 14
ATR_PERIOD = 14
STOCH_PERIOD = 14
STOCH_SMOOTH = 3
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
SMA_WINDOWS = (20, 50, 200)
RETURN_LAGS = (1, 4, 24)
VOL_WINDOWS = (24, 120)
RANGE_WINDOWS = (24, 120)


def _wilder(series: pd.Series, period: int) -> pd.Series:
    """Moyenne lissée de Wilder (= EMA d'alpha 1/period), causale."""
    return series.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """RSI de Wilder, entre 0 et 100."""
    delta = close.diff()
    gain = _wilder(delta.clip(lower=0), period)
    loss = _wilder(-delta.clip(upper=0), period)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100 - 100 / (1 + gain / loss)
    # pertes nulles sur la période : RSI = 100 (et 50 si aucune variation du tout)
    out = out.where(loss != 0, np.where(gain > 0, 100.0, 50.0))
    return out.where(gain.notna())


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(
        axis=1
    )


def build_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Calcule toutes les features. Les premières lignes (préchauffage) contiennent des NaN."""
    o, h, l, c = bars["open"], bars["high"], bars["low"], bars["close"]  # noqa: E741
    f = pd.DataFrame(index=bars.index)
    log_c = np.log(c)

    # --- rendements passés (log-returns)
    for n in RETURN_LAGS:
        f[f"logret_{n}"] = log_c - log_c.shift(n)

    # --- moyennes mobiles : écart relatif du prix et des MM entre elles
    sma = {n: c.rolling(n).mean() for n in SMA_WINDOWS}
    for n in SMA_WINDOWS:
        f[f"dist_sma_{n}"] = c / sma[n] - 1
    f["sma_20_50"] = sma[20] / sma[50] - 1
    f["sma_50_200"] = sma[50] / sma[200] - 1

    # --- RSI
    f["rsi_14"] = rsi(c)

    # --- MACD, normalisé par le prix pour être comparable dans le temps
    ema_fast = c.ewm(span=MACD_FAST, adjust=False, min_periods=MACD_FAST).mean()
    ema_slow = c.ewm(span=MACD_SLOW, adjust=False, min_periods=MACD_SLOW).mean()
    macd = ema_fast - ema_slow
    signal = macd.ewm(span=MACD_SIGNAL, adjust=False, min_periods=MACD_SIGNAL).mean()
    f["macd_pct"] = macd / c
    f["macd_signal_pct"] = signal / c
    f["macd_hist_pct"] = (macd - signal) / c

    # --- stochastique %K / %D
    lowest = l.rolling(STOCH_PERIOD).min()
    highest = h.rolling(STOCH_PERIOD).max()
    f["stoch_k"] = 100 * (c - lowest) / (highest - lowest)
    f["stoch_d"] = f["stoch_k"].rolling(STOCH_SMOOTH).mean()

    # --- volatilité
    f["atr_14_pct"] = _wilder(true_range(h, l, c), ATR_PERIOD) / c
    for n in VOL_WINDOWS:
        f[f"vol_{n}"] = f["logret_1"].rolling(n).std()

    # --- position dans le range récent
    for n in RANGE_WINDOWS:
        hh, ll = h.rolling(n).max(), l.rolling(n).min()
        f[f"range_pos_{n}"] = (c - ll) / (hh - ll)
        f[f"dist_high_{n}"] = c / hh - 1
        f[f"dist_low_{n}"] = c / ll - 1

    # --- calendrier (UTC) : sessions Asie / Europe / US
    hour = bars.index.hour
    f["hour_utc"] = hour
    f["day_of_week"] = bars.index.day_of_week
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    # --- forme de la bougie
    f["body_pct"] = (c - o) / o
    f["upper_wick_pct"] = (h - np.maximum(o, c)) / c
    f["lower_wick_pct"] = (np.minimum(o, c) - l) / c
    f["range_pct"] = (h - l) / c

    # --- trou avant la bougie (1 = continuité normale, ~49 après un week-end)
    f["gap_hours"] = bars.index.to_series().diff().dt.total_seconds().to_numpy() / 3600

    return f.astype("float64")


FEATURE_COLUMNS: tuple[str, ...] = tuple(
    build_features(
        pd.DataFrame(
            {k: [1.0, 1.0] for k in ("open", "high", "low", "close", "volume")},
            index=pd.date_range("2020-01-01", periods=2, freq="h", tz="UTC"),
        )
    ).columns
)
