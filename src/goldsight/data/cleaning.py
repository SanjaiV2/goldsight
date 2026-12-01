"""Nettoyage des bougies brutes (le fichier brut n'est jamais modifié : on travaille sur une copie).

Règles (chacune opère ligne par ligne, donc n'utilise aucune information future) :
- on retire les bougies non alignées sur l'heure pile ;
- on retire les doublons d'horodatage, les NaN, les prix <= 0 et les OHLC incohérentes ;
- on retire les bougies **plates** (high == low) : sur un actif aussi liquide que le gold,
  une heure sans aucune variation est une cotation fantôme en marché fermé (pause
  quotidienne, férié), pas un vrai échange. Dukascopy en contient 47 sur 2016-2026, avec
  un volume nul ou quasi nul.

Retirer une bougie crée un trou : c'est voulu. Les labels cherchent le close à T+4 h par
horodatage exact, donc un échantillon dont la cible a été retirée est abandonné.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class CleaningReport:
    n_input: int
    n_misaligned: int
    n_duplicates: int
    n_invalid: int  # NaN, prix <= 0, OHLC incohérente
    n_flat: int

    @property
    def n_removed(self) -> int:
        return self.n_misaligned + self.n_duplicates + self.n_invalid + self.n_flat

    def summary(self) -> str:
        return (
            f"Nettoyage : {self.n_input} bougies en entrée, {self.n_removed} retirées "
            f"(non alignées={self.n_misaligned}, doublons={self.n_duplicates}, "
            f"invalides={self.n_invalid}, plates={self.n_flat})"
        )


def clean_bars(bars: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Renvoie une copie nettoyée des bougies et le détail de ce qui a été retiré."""
    df = bars.sort_index()
    n_input = len(df)

    aligned = (df.index.minute == 0) & (df.index.second == 0)
    n_misaligned = int((~aligned).sum())
    df = df[aligned]

    dup = df.index.duplicated(keep="last")
    n_duplicates = int(dup.sum())
    df = df[~dup]

    prices = df[["open", "high", "low", "close"]]
    body_high = df[["open", "close"]].max(axis=1)
    body_low = df[["open", "close"]].min(axis=1)
    invalid = (
        prices.isna().any(axis=1)
        | (prices <= 0).any(axis=1)
        | (df["high"] < body_high)
        | (df["low"] > body_low)
    )
    n_invalid = int(invalid.sum())
    df = df[~invalid]

    flat = df["high"] == df["low"]
    n_flat = int(flat.sum())
    df = df[~flat]

    report = CleaningReport(n_input, n_misaligned, n_duplicates, n_invalid, n_flat)
    return df.copy(), report
