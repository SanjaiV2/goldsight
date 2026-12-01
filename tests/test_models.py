"""Tests de la phase 2 : métriques, baselines, validation glissante, honnêteté du pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from goldsight.features.indicators import FEATURE_COLUMNS
from goldsight.features.labels import LABEL_CODES, classify_return
from goldsight.models import train as train_mod
from goldsight.models.baselines import MajorityBaseline, RandomBaseline, TrendBaseline
from goldsight.models.estimators import make_lightgbm, make_logistic
from goldsight.models.evaluation import block_bootstrap_ci, brier_multiclass, evaluate
from goldsight.models.walk_forward import fit_and_evaluate, walk_forward_folds
from goldsight.split import HoldoutLeakError, split_train_test

FEATURES = list(FEATURE_COLUMNS)


def make_samples(
    signal: float = 0.0,
    start: str = "2016-01-04",
    end: str = "2025-06-20",
    freq: str = "6h",
    seed: int = 0,
    threshold: float = 0.0004,
) -> pd.DataFrame:
    """Échantillons synthétiques au format du jeu de données. Le rendement futur dépend
    de la feature `logret_1` avec une force `signal` (0 = pur bruit)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq=freq, tz="UTC", name="timestamp")
    df = pd.DataFrame(rng.normal(0, 1, (len(idx), len(FEATURES))), index=idx, columns=FEATURES)
    df["hour_utc"] = idx.hour.astype(float)
    df["day_of_week"] = idx.day_of_week.astype(float)
    ret = 0.003 * (signal * df["logret_1"] + rng.normal(0, 1, len(idx))) + 0.0003
    df["target_time"] = idx + pd.Timedelta(hours=4)
    df["close"] = 2000.0
    df["close_future"] = 2000.0 * (1 + ret)
    df["future_return"] = ret
    df["label"] = classify_return(ret, threshold)
    df["label_code"] = df["label"].map(LABEL_CODES).astype("int8")
    return df


# ------------------------------------------------------------------ métriques


def test_metriques_cas_calcule_a_la_main() -> None:
    y = np.array([1, 1, -1, 0, 1])
    p = np.array([1, -1, -1, 1, 0])
    r = evaluate(y, p, majority_class=1, future_return=np.array([0.01, 0.01, -0.01, 0.0, 0.02]))
    m = r.metrics
    assert m["accuracy"] == pytest.approx(2 / 5)
    assert m["majority_accuracy"] == pytest.approx(3 / 5)
    assert m["skill_vs_majority"] == pytest.approx(-1 / 5)
    assert m["coverage"] == pytest.approx(4 / 5)
    # signaux : (1 ok) (-1 vs 1 ko) (-1 ok) (1 vs neutre ko) → 2/4, le neutre compte en échec
    assert m["signal_accuracy"] == pytest.approx(0.5)
    assert m["signal_direction_rate"] == pytest.approx(2 / 4)
    assert r.confusion.tolist() == [[1, 0, 0], [0, 0, 1], [1, 1, 1]]


def test_brier_et_climatologie() -> None:
    y = np.array([-1, 0, 1])
    assert brier_multiclass(y, np.eye(3)) == pytest.approx(0.0)
    r = evaluate(y, y, 1, proba=np.eye(3) * 0.98 + 0.02 / 3, train_frequencies=np.ones(3) / 3)
    assert r.metrics["log_loss"] < r.metrics["climatology_log_loss"]


def test_bootstrap_en_blocs() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(1.0, 1.0, 2000)
    blocks = np.repeat(np.arange(200), 10)
    lo, hi = block_bootstrap_ci(lambda i: float(x[i].mean()), blocks, n_boot=300)
    assert lo < 1.0 < hi and hi - lo < 0.2
    assert (lo, hi) == block_bootstrap_ci(lambda i: float(x[i].mean()), blocks, n_boot=300)


# ------------------------------------------------------------------ baselines


def test_baselines() -> None:
    s = make_samples(end="2016-06-01")
    X, y = s[FEATURES], s["label_code"]  # noqa: N806
    maj = MajorityBaseline().fit(X, y)
    assert maj.majority_ == int(y.value_counts().idxmax())
    assert (maj.predict(X) == maj.majority_).all()
    assert maj.predict_proba(X)[0].sum() == pytest.approx(1.0)

    trend = TrendBaseline().predict(X)
    assert ((trend == 1) == (X["dist_sma_200"] > 0)).all()

    rnd = RandomBaseline(seed=3).predict(X)
    assert set(np.unique(rnd)) == {-1, 1}  # jamais neutre
    assert abs(rnd.mean()) < 0.1
    assert (rnd == RandomBaseline(seed=3).predict(X)).all()


# ------------------------------------------------------------------ validation glissante


def test_plis_chronologiques_dans_le_train() -> None:
    train, _ = split_train_test(make_samples())
    folds = list(walk_forward_folds(train))
    assert [f.label for f in folds] == ["2018", "2019", "2020", "2021", "2022"]
    for f in folds:
        assert f.train["target_time"].max() < f.val.index.min()  # purge
        assert f.val.index.year.unique().tolist() == [int(f.label)]
        assert f.val["target_time"].max() <= train["target_time"].max()
    # fenêtre croissante
    sizes = [len(f.train) for f in folds]
    assert sizes == sorted(sizes)


def test_plis_refusent_annees_hors_train_et_coffre_fort() -> None:
    train, _ = split_train_test(make_samples())
    with pytest.raises(ValueError):
        list(walk_forward_folds(train, [2024]))
    with pytest.raises(HoldoutLeakError):
        list(walk_forward_folds(make_samples(end="2025-09-01")))


class SpyModel:
    """Vérifie que fit ne voit que le passé."""

    def __init__(self, limit: pd.Timestamp) -> None:
        self.limit = limit

    def fit(self, X: pd.DataFrame, y: Any) -> SpyModel:  # noqa: N803
        assert X.index.max() < self.limit
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return np.ones(len(X), dtype=int)


def test_fit_ne_voit_jamais_l_evaluation() -> None:
    train, test = split_train_test(make_samples())
    fit_and_evaluate(SpyModel(test.index.min()), train, test, FEATURES)
    with pytest.raises(ValueError, match="chevauche"):
        fit_and_evaluate(SpyModel(test.index.max()), test, train, FEATURES)


def test_standardisation_apprise_sur_le_train_seul() -> None:
    train, test = split_train_test(make_samples())
    train = train.assign(vol_24=train["vol_24"] + 5.0)  # décalage visible du train
    model = make_logistic(FEATURES, C=1.0)
    fit_and_evaluate(model, train, test, FEATURES)
    scaler = model.named_steps["prep"].named_transformers_["num"]
    numeric = [c for c in FEATURES if c not in ("hour_utc", "day_of_week")]
    mean = dict(zip(numeric, scaler.mean_, strict=True))
    assert mean["vol_24"] == pytest.approx(train["vol_24"].mean())


# ------------------------------------------------------------------ honnêteté du pipeline


@pytest.mark.parametrize(
    "factory",
    [
        lambda: make_logistic(FEATURES, C=1.0),
        lambda: make_lightgbm(FEATURES, num_leaves=7, n_estimators=100),
    ],
)
def test_signal_plante_est_trouve(factory: Any) -> None:
    train, test = split_train_test(make_samples(signal=1.5))
    m = fit_and_evaluate(factory(), train, test, FEATURES).metrics
    assert m["skill_vs_majority"] > 0.10
    assert m["log_loss"] < m["climatology_log_loss"]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: make_logistic(FEATURES, C=0.01),
        lambda: make_lightgbm(FEATURES, num_leaves=7, n_estimators=100),
    ],
)
def test_pur_bruit_pas_d_avantage_invente(factory: Any) -> None:
    """Sur du bruit pur, aucun avantage ne doit apparaître hors échantillon."""
    train, test = split_train_test(make_samples(signal=0.0, seed=7))
    m = fit_and_evaluate(factory(), train, test, FEATURES).metrics
    assert m["skill_vs_majority"] < 0.02
    assert m["log_loss"] > m["climatology_log_loss"] - 0.005


# ------------------------------------------------------------------ bout en bout


def test_run_bout_en_bout_sur_bruit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        train_mod,
        "MODEL_FAMILIES",
        {
            "logistique": (make_logistic, [{"C": 0.01}]),
            "lightgbm": (make_lightgbm, [{"num_leaves": 7, "n_estimators": 30}]),
        },
    )
    samples = make_samples(signal=0.0, seed=11, freq="12h")
    meta = {"feature_columns": FEATURES, "neutral_threshold": 0.0004, "raw_sha256": "test"}
    summary = train_mod.run(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        report_dir=tmp_path,
        loader=lambda: (samples, meta),
    )
    assert set(summary["verdicts"]) == {"logistique", "lightgbm"}
    assert summary["beats_baselines"] is False  # du bruit ne doit jamais « battre » les baselines
    report = (tmp_path / "phase2.md").read_text()
    assert "Bat les baselines : NON" in report
    assert (tmp_path / "phase2.json").exists()

    import mlflow

    runs = mlflow.search_runs(experiment_names=["goldsight-phase2"])
    assert len(runs) == 3 * 2 + 2 * 2  # baselines (wf + dev-test) + modèles (wf + dev-test)
