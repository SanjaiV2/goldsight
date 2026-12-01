"""Découpage chronologique strict, avec purge aux frontières.

Un échantillon T a deux instants : son entrée T et sa cible `target_time` (T+4 h). Pour
qu'aucune information ne traverse une frontière, un échantillon n'appartient à un segment
[début, fin[ que si **T >= début ET target_time < fin**. Les échantillons qui chevauchent
une frontière (T avant, cible après) sont **purgés** : sinon le label d'une ligne
d'entraînement serait calculé avec un prix de la période de test.

Jamais de mélange aléatoire : chaque segment reste dans l'ordre du temps.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import pandas as pd

from goldsight.config import DEV_TEST_START, HOLDOUT_START


def _ts(x: str | pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def chronological_split(
    samples: pd.DataFrame, boundaries: Sequence[str | pd.Timestamp]
) -> list[pd.DataFrame]:
    """Coupe `samples` en len(boundaries) + 1 segments consécutifs, purgés aux frontières.

    `samples` doit avoir un index trié (T) et une colonne `target_time`.
    """
    if not samples.index.is_monotonic_increasing:
        raise ValueError("Les échantillons doivent être triés chronologiquement.")
    cuts = [_ts(b) for b in boundaries]
    if cuts != sorted(cuts) or len(set(cuts)) != len(cuts):
        raise ValueError("Les frontières doivent être strictement croissantes.")

    edges: list[pd.Timestamp | None] = [None, *cuts, None]
    segments = []
    for start, end in itertools.pairwise(edges):
        mask = pd.Series(True, index=samples.index)
        if start is not None:
            mask &= samples.index >= start
        if end is not None:
            mask &= samples["target_time"] < end
        segments.append(samples[mask.to_numpy()])
    return segments


def split_dev_holdout(
    samples: pd.DataFrame, holdout_start: str | pd.Timestamp = HOLDOUT_START
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sépare la période de développement et le coffre-fort (holdout)."""
    dev, holdout = chronological_split(samples, [holdout_start])
    return dev, holdout


def split_train_test(
    dev: pd.DataFrame, test_start: str | pd.Timestamp = DEV_TEST_START
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Découpage simple train / test À L'INTÉRIEUR de la période de développement."""
    assert_no_holdout(dev)
    train, test = chronological_split(dev, [test_start])
    return train, test


class HoldoutLeakError(RuntimeError):
    """Des données du coffre-fort se retrouvent là où elles n'ont rien à faire."""


def assert_no_holdout(
    samples: pd.DataFrame, holdout_start: str | pd.Timestamp = HOLDOUT_START
) -> None:
    """Lève HoldoutLeakError si une ligne (entrée OU cible) touche la période du coffre-fort.

    À appeler au début de tout code d'entraînement, de sélection ou d'analyse (phases 2-4).
    """
    start = _ts(holdout_start)
    if len(samples) == 0:
        return
    if samples.index.max() >= start:
        raise HoldoutLeakError(f"Entrées postérieures au début du coffre-fort ({start}).")
    if "target_time" in samples and samples["target_time"].max() >= start:
        raise HoldoutLeakError(f"Cibles postérieures au début du coffre-fort ({start}).")
