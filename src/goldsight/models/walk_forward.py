"""Validation glissante (walk-forward) À L'INTÉRIEUR du train de développement.

Fenêtre d'entraînement croissante, évaluation sur l'année suivante, on avance d'un an :

    pli 1 : entraîne 2016-2017 → évalue 2018
    pli 2 : entraîne 2016-2018 → évalue 2019
    ...
    pli 5 : entraîne 2016-2021 → évalue 2022

Chaque frontière est purgée (voir `goldsight.split`). Le dev-test (2023 → juin 2025) et le
coffre-fort ne sont jamais vus ici.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from goldsight.models.evaluation import CLASSES, EvalResult, evaluate
from goldsight.split import assert_no_holdout, chronological_split

DEFAULT_VAL_YEARS: tuple[int, ...] = (2018, 2019, 2020, 2021, 2022)


@dataclass(frozen=True)
class Fold:
    number: int
    train: pd.DataFrame
    val: pd.DataFrame

    @property
    def label(self) -> str:
        return f"{self.val.index.min():%Y}"


def walk_forward_folds(
    train: pd.DataFrame, val_years: Sequence[int] = DEFAULT_VAL_YEARS
) -> Iterator[Fold]:
    """Génère les plis ; lève une erreur si une année demandée dépasse le train."""
    assert_no_holdout(train)
    last = train.index.max()
    for i, year in enumerate(val_years, start=1):
        start, end = pd.Timestamp(f"{year}-01-01", tz="UTC"), pd.Timestamp(
            f"{year + 1}-01-01", tz="UTC"
        )
        if start > last:
            raise ValueError(f"L'année {year} n'est pas dans le train (fin {last}).")
        before, during, _after = chronological_split(train, [start, end])
        yield Fold(number=i, train=before, val=during)


def class_frequencies(y: pd.Series | np.ndarray) -> np.ndarray:
    counts = pd.Series(np.asarray(y)).value_counts().reindex(CLASSES, fill_value=0)
    return (counts / counts.sum()).to_numpy(dtype=float)


def majority_class(y: pd.Series | np.ndarray) -> int:
    return int(CLASSES[int(np.argmax(class_frequencies(y)))])


def fit_and_evaluate(
    model: Any,
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    feature_columns: Sequence[str],
    target: str = "label_code",
) -> EvalResult:
    """Entraîne sur `train` seul, évalue sur `evaluation`. Point de passage unique."""
    assert_no_holdout(train)
    assert_no_holdout(evaluation)
    if train["target_time"].max() >= evaluation.index.min():
        raise ValueError("Le train chevauche l'évaluation : découpage non chronologique.")

    cols = list(feature_columns)
    model.fit(train[cols], train[target])
    y_pred = np.asarray(model.predict(evaluation[cols]), dtype=int)
    proba = None
    if hasattr(model, "predict_proba"):
        raw = np.asarray(model.predict_proba(evaluation[cols]))
        classes = list(getattr(model, "classes_", CLASSES))
        proba = np.zeros((len(evaluation), len(CLASSES)))
        for j, c in enumerate(classes):
            proba[:, CLASSES.index(int(c))] = raw[:, j]
    result = evaluate(
        evaluation[target],
        y_pred,
        majority_class=majority_class(train[target]),
        future_return=evaluation["future_return"],
        proba=proba,
        train_frequencies=class_frequencies(train[target]),
    )
    result.extras.update({"y_pred": y_pred, "proba": proba, "model": model})
    return result


def run_walk_forward(
    make_model: Callable[[], Any],
    train: pd.DataFrame,
    feature_columns: Sequence[str],
    val_years: Sequence[int] = DEFAULT_VAL_YEARS,
) -> list[tuple[Fold, EvalResult]]:
    """Évalue un modèle (fabriqué à neuf pour chaque pli) sur tous les plis."""
    return [
        (fold, fit_and_evaluate(make_model(), fold.train, fold.val, feature_columns))
        for fold in walk_forward_folds(train, val_years)
    ]


def mean_metrics(results: Sequence[tuple[Fold, EvalResult]]) -> dict[str, float]:
    frame = pd.DataFrame([r.metrics for _, r in results])
    return frame.mean(numeric_only=True).to_dict()
