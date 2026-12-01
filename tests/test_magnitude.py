"""Tests du pivot « ampleur » : cible, baselines, métriques, protocole, honnêteté."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from goldsight.features.indicators import FEATURE_COLUMNS
from goldsight.magnitude import train as mag
from goldsight.magnitude.baselines import (
    HourSeasonalityBaseline,
    MajorityBaseline,
    PersistenceBaseline,
    PersistencePlusHourBaseline,
)
from goldsight.magnitude.evaluation import (
    evaluate_binary,
    expected_calibration_error,
    paired_comparison,
)
from goldsight.magnitude.models import (
    is_log_feature,
    make_lightgbm_binary,
    make_logistic_binary,
)
from goldsight.magnitude.target import binarize, notable_threshold, regression_target
from goldsight.models.walk_forward import walk_forward_folds
from goldsight.split import HoldoutLeakError, split_train_test

FEATURES = list(FEATURE_COLUMNS)


def vol_world(signal: float = 0.0, seed: int = 0, end: str = "2025-06-20") -> pd.DataFrame:
    """Monde synthétique : volatilité σ_t en grappes (AR(1) sur log σ).

    - `rv_12` mesure σ_t exactement : c'est la seule mesure informative de la volatilité ;
    - les autres mesures de persistance sont du bruit ;
    - ampleur future = σ_t · |N(0,1)| · exp(signal · x), x = feature `rsi_14`.
    Avec signal = 0, RIEN ne peut battre la persistance sur `rv_12`.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2016-01-04", end, freq="6h", tz="UTC", name="timestamp")
    n = len(idx)
    log_sigma = np.empty(n)
    log_sigma[0] = 0.0
    for t in range(1, n):
        log_sigma[t] = 0.97 * log_sigma[t - 1] + rng.normal(0, 0.15)
    sigma = 0.002 * np.exp(log_sigma)
    df = pd.DataFrame(rng.normal(0, 1, (n, len(FEATURES))), index=idx, columns=FEATURES)
    df["hour_utc"] = idx.hour.astype(float)
    df["day_of_week"] = idx.day_of_week.astype(float)
    df["rv_12"] = sigma
    for f in ("abs_logret_4", "vol_24", "atr_14_pct"):
        df[f] = 0.002 * np.exp(rng.normal(0, 0.5, n))
    move = sigma * np.abs(rng.normal(0, 1, n)) * np.exp(signal * df["rsi_14"].to_numpy())
    df["target_time"] = idx + pd.Timedelta(hours=4)
    df["future_return"] = move * rng.choice([-1, 1], n)
    df["move_abs"] = move
    return df


TINY_FAMILIES = {
    "logistique": (make_logistic_binary, [{"C": 0.1}]),
    "lightgbm": (make_lightgbm_binary, [{"num_leaves": 7, "n_estimators": 80}]),
}


def run_world(tmp_path: Path, samples: pd.DataFrame) -> dict[str, Any]:
    meta = {"feature_columns": FEATURES, "raw_sha256": "test"}
    return mag.run(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        report_dir=tmp_path,
        loader=lambda: (samples, meta),
        model_families=TINY_FAMILIES,
    )


# ------------------------------------------------------------------ cible


def test_seuil_et_binarisation() -> None:
    moves = pd.Series([0.001, 0.002, 0.003, 0.004])
    thr = notable_threshold(moves, 0.5)
    assert thr == pytest.approx(0.0025)
    assert binarize(moves, thr).tolist() == [0, 0, 1, 1]
    assert binarize(pd.Series([thr]), thr).tolist() == [0]  # strictement au-dessus
    with pytest.raises(ValueError):
        notable_threshold(moves, 1.0)
    with pytest.raises(ValueError):
        notable_threshold(pd.Series([-0.1, 0.2]), 0.5)
    assert regression_target(pd.Series([0.0, np.e])).tolist() == pytest.approx([np.log(1e-6), 1.0])


def test_seuil_de_chaque_pli_appris_sur_son_train(monkeypatch: pytest.MonkeyPatch) -> None:
    train, _ = split_train_test(vol_world())
    folds = list(walk_forward_folds(train))
    seen: list[pd.Timestamp] = []
    real = mag.notable_threshold

    def spy(moves: pd.Series, q: float) -> float:
        seen.append(moves.index.max())
        return real(moves, q)

    monkeypatch.setattr(mag, "notable_threshold", spy)
    mag.walk_forward(MajorityBaseline, folds, 0.5, FEATURES)
    for last, fold in zip(seen, folds, strict=True):
        assert last < fold.val.index.min()


class SpyModel:
    def fit(self, X: pd.DataFrame, y: Any) -> SpyModel:  # noqa: N803
        assert {"move_abs", "future_return", "target_time"}.isdisjoint(X.columns)
        return self

    def predict_proba_notable(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        assert "move_abs" not in X.columns
        return np.full(len(X), 0.5)


def test_les_modeles_ne_voient_que_les_features() -> None:
    train, test = split_train_test(vol_world())
    mag.fit_predict(SpyModel, train, test, 0.002, FEATURES)
    with pytest.raises(ValueError, match="chevauche"):
        mag.fit_predict(SpyModel, test, train, 0.002, FEATURES)
    late = vol_world(end="2025-09-01")
    with pytest.raises(HoldoutLeakError):
        mag.fit_predict(SpyModel, late, late, 0.002, FEATURES)


# ------------------------------------------------------------------ baselines


def test_baselines() -> None:
    s = vol_world()
    y = binarize(s["move_abs"], notable_threshold(s["move_abs"]))
    p = PersistenceBaseline("rv_12").fit(s, y).predict_proba_notable(s)
    order = np.argsort(s["rv_12"].to_numpy())
    assert np.all(np.diff(p[order]) >= -1e-12)  # plus de volatilité récente → plus probable
    assert MajorityBaseline().fit(s, y).predict_proba_notable(s[:3]).tolist() == [y.mean()] * 3

    hours = s.assign(hour_utc=np.where(np.arange(len(s)) % 2, 14.0, 3.0))
    y_h = pd.Series((hours["hour_utc"] == 14).astype(int).to_numpy())
    ph = HourSeasonalityBaseline().fit(hours, y_h).predict_proba_notable(hours)
    assert ph[hours["hour_utc"] == 14].min() > 0.99 and ph[hours["hour_utc"] == 3].max() < 0.01
    pph = PersistencePlusHourBaseline("rv_12").fit(hours, y_h).predict_proba_notable(hours)
    assert pph[hours["hour_utc"] == 14].mean() > 0.9


def test_transformation_log_des_mesures_de_volatilite() -> None:
    assert is_log_feature("rv_12") and is_log_feature("atr_14_pct") and is_log_feature("seas_next4")
    assert not is_log_feature("rv_ratio_12_240") and not is_log_feature("rsi_14")


# ------------------------------------------------------------------ métriques


def test_metriques_binaires() -> None:
    y = np.array([0, 0, 1, 1])
    m = evaluate_binary(y, np.array([0.1, 0.4, 0.6, 0.9]))
    assert m["auc"] == 1.0 and m["accuracy"] == 1.0
    assert m["confusion"] == [[2, 0], [0, 2]]
    m = evaluate_binary(y, np.array([0.9, 0.6, 0.4, 0.1]))
    assert m["auc"] == 0.0 and m["confusion"] == [[0, 2], [2, 0]]


def test_calibration() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 50_000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.01  # bien calibré
    assert expected_calibration_error(y, np.clip(p + 0.2, 0, 1)) > 0.1  # trop confiant


def test_comparaison_appariee() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 3000)
    good = np.clip(y * 0.6 + 0.2 + rng.normal(0, 0.05, y.size), 0.01, 0.99)
    blocks = np.repeat(np.arange(300), 10)
    c = paired_comparison(y, good, np.full(y.size, 0.5), blocks, n_boot=200)
    assert c["auc"]["ci_low"] > 0.2 and c["log_loss"]["ci_low"] > 0
    c0 = paired_comparison(y, good, good, blocks, n_boot=50)
    assert c0["log_loss"]["delta"] == 0.0


# ------------------------------------------------------------------ honnêteté de bout en bout


def test_monde_persistance_pure_on_ne_bat_pas(tmp_path: Path) -> None:
    s = run_world(tmp_path, vol_world(signal=0.0, seed=3))
    assert s["persistence_name"] == "persistance rv_12"  # la bonne mesure est retrouvée
    assert s["beats_persistence"] is False
    assert "NON, on ne bat pas la persistance" in (tmp_path / "magnitude.md").read_text()


def test_monde_avec_signal_supplementaire_on_bat(tmp_path: Path) -> None:
    s = run_world(tmp_path, vol_world(signal=0.8, seed=4))
    assert s["beats_persistence"] is True
    assert s["beats_persistence_hour"] is True


def test_mlflow_trace_chaque_essai(tmp_path: Path) -> None:
    run_world(tmp_path, vol_world(seed=5))
    import mlflow

    runs = mlflow.search_runs(experiment_names=["goldsight-magnitude"])
    # wf : majoritaire, heure, 4 persistances, persistance+heure, 2 modèles = 9
    # dev-test : 4 baselines + 2 modèles = 6 ; verdicts : 2
    assert len(runs) == 9 + 6 + 2
    assert set(runs["tags.stage"]) == {"walk_forward", "dev_test", "verdict"}
