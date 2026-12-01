"""Contrôle qualité des bougies H1 : horodatage UTC et continuité.

Le gold n'est pas coté 24 h/24 :
- **week-end** : fermeture vendredi soir (~21-22 h UTC), réouverture dimanche soir
  (~22-23 h UTC) ;
- **pause quotidienne** d'environ 1 h (vers 21-22 h UTC selon l'heure d'été/hiver) ;
- **jours fériés** (Noël, Nouvel An, Vendredi saint…) : séances raccourcies ou absentes.

On classe donc chaque trou entre deux bougies consécutives :
`weekend`, `daily_break` (attendus) ou `other` (à examiner à la main : férié ou vrai trou).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from goldsight.config import OHLCV_COLUMNS

ONE_HOUR = pd.Timedelta(hours=1)
# Heures UTC où peut tomber la pause quotidienne (décale d'1 h avec l'heure d'été US).
DAILY_BREAK_HOURS_UTC: frozenset[int] = frozenset({20, 21, 22, 23})
SATURDAY = 5


@dataclass(frozen=True)
class Gap:
    """Trou entre deux bougies consécutives."""

    before: pd.Timestamp  # dernière bougie avant le trou
    after: pd.Timestamp  # première bougie après le trou
    missing_bars: int
    kind: str  # "weekend" | "daily_break" | "other"


@dataclass
class QualityReport:
    n_bars: int
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    is_utc: bool
    is_sorted: bool
    n_duplicates: int
    n_misaligned: int  # bougies qui ne commencent pas pile à l'heure
    n_nan: int  # valeurs manquantes dans les prix OHLC
    n_ohlc_inconsistent: int  # high < max(open, close) ou low > min(open, close)
    n_nonpositive: int
    gaps: list[Gap] = field(default_factory=list)

    def gaps_by_kind(self) -> dict[str, int]:
        counts = {"weekend": 0, "daily_break": 0, "other": 0}
        for g in self.gaps:
            counts[g.kind] += 1
        return counts

    @property
    def other_gaps(self) -> list[Gap]:
        return [g for g in self.gaps if g.kind == "other"]

    @property
    def is_structurally_valid(self) -> bool:
        """Contrôles bloquants. Les trous `other` ne bloquent pas : ils sont signalés."""
        return (
            self.n_bars > 0
            and self.is_utc
            and self.is_sorted
            and self.n_duplicates == 0
            and self.n_misaligned == 0
            and self.n_nan == 0
            and self.n_ohlc_inconsistent == 0
            and self.n_nonpositive == 0
        )

    def summary(self) -> str:
        k = self.gaps_by_kind()
        lines = [
            f"Bougies           : {self.n_bars}  ({self.start} → {self.end})",
            f"Index UTC         : {'OK' if self.is_utc else 'NON'}",
            f"Trié / doublons   : {'OK' if self.is_sorted else 'NON'} / {self.n_duplicates}",
            f"Non alignées (h)  : {self.n_misaligned}",
            f"NaN OHLC          : {self.n_nan}",
            f"OHLC incohérentes : {self.n_ohlc_inconsistent}",
            f"Prix <= 0         : {self.n_nonpositive}",
            f"Trous             : week-end={k['weekend']}, pause quotidienne={k['daily_break']}, "
            f"autres={k['other']}",
        ]
        for g in self.other_gaps[:15]:
            lines.append(
                f"   - autre trou : {g.before} → {g.after} ({g.missing_bars} bougies manquantes)"
            )
        if len(self.other_gaps) > 15:
            lines.append(f"   … et {len(self.other_gaps) - 15} autres")
        lines.append(
            f"VERDICT structure : {'VALIDE' if self.is_structurally_valid else 'INVALIDE'}"
        )
        return "\n".join(lines)


def classify_gap(before: pd.Timestamp, after: pd.Timestamp) -> Gap:
    """Classe le trou entre deux bougies H1 consécutives `before` < `after` (en UTC)."""
    delta = after - before
    missing = int(delta / ONE_HOUR) - 1
    missing_hours = pd.date_range(before + ONE_HOUR, after - ONE_HOUR, freq="h")

    covers_saturday = any(ts.day_of_week == SATURDAY for ts in missing_hours)
    if covers_saturday and delta <= pd.Timedelta(days=3):
        kind = "weekend"
    elif 1 <= missing <= 2 and all(ts.hour in DAILY_BREAK_HOURS_UTC for ts in missing_hours):
        kind = "daily_break"
    else:
        kind = "other"
    return Gap(before=before, after=after, missing_bars=missing, kind=kind)


def check_quality(df: pd.DataFrame) -> QualityReport:
    """Analyse un DataFrame de bougies H1 au schéma standard."""
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        raise TypeError("L'index doit être un DatetimeIndex.")

    is_utc = idx.tz is not None and str(idx.tz) == "UTC"
    prices = df[[c for c in OHLCV_COLUMNS if c != "volume"]]

    gaps: list[Gap] = []
    if len(idx) > 1 and idx.is_monotonic_increasing:
        diffs = idx[1:] - idx[:-1]
        for i in (diffs > ONE_HOUR).nonzero()[0]:
            gaps.append(classify_gap(idx[i], idx[i + 1]))

    body_high = df[["open", "close"]].max(axis=1)
    body_low = df[["open", "close"]].min(axis=1)

    return QualityReport(
        n_bars=len(df),
        start=idx.min() if len(idx) else None,
        end=idx.max() if len(idx) else None,
        is_utc=is_utc,
        is_sorted=bool(idx.is_monotonic_increasing),
        n_duplicates=int(idx.duplicated().sum()),
        n_misaligned=int(((idx.minute != 0) | (idx.second != 0)).sum()),
        n_nan=int(prices.isna().to_numpy().sum()),
        n_ohlc_inconsistent=int(((df["high"] < body_high) | (df["low"] > body_low)).sum()),
        n_nonpositive=int((prices <= 0).to_numpy().sum()),
        gaps=gaps,
    )


def best_lag_hours(reference: pd.DataFrame, other: pd.DataFrame, max_lag: int = 6) -> int:
    """Décalage horaire (en heures) qui maximise la corrélation des rendements H1 de
    deux sources pour le même actif.

    Sert à vérifier l'horodatage d'une source contre une autre : si les deux sont bien
    en UTC, le meilleur décalage est 0. Un résultat de ±1 h trahit typiquement un problème
    d'heure d'été ; ±5 h, un horodatage en heure de New York pris pour de l'UTC.
    """
    ret_ref = reference["close"].pct_change()
    ret_oth = other["close"].pct_change()
    corr = {
        lag: ret_ref.corr(ret_oth.shift(lag, freq="h").reindex(ret_ref.index))
        for lag in range(-max_lag, max_lag + 1)
    }
    return max(corr, key=lambda k: corr[k])
