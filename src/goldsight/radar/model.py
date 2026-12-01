"""Modèle de production du radar : entraînement, calibration, sauvegarde.

    uv run goldsight-train-radar

Choix (tous justifiés par des analyses SANS le coffre-fort) :
- features « volatilité + heure » (18) : l'ablation post-hoc en validation glissante dans le
  train montrait qu'elles font aussi bien que les 45 ;
- LightGBM 7 feuilles / 500 arbres : configuration retenue au pivot ;
- seuil « notable » FIGÉ = médiane des ampleurs 2016-2022 (0,161 %), le même pour
  l'entraînement, la calibration et le direct ;
- calibration vérifiée sur des prédictions HORS ÉCHANTILLON (validation glissante annuelle
  2018 → juin 2025). Une calibration de Platt est essayée et son effet mesuré honnêtement
  (pour chaque année, Platt appris sur les années précédentes seulement). Règle fixée à
  l'avance : Platt n'est conservé QUE s'il réduit l'ECE hors échantillon ; sinon la sortie
  brute, dont la calibration est vérifiée, est utilisée telle quelle ;
- modèle final entraîné sur toute la période de développement (≤ juin 2025). Le coffre-fort
  n'est jamais lu ; le jugement final se fera EN DIRECT (journal + calibration live).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from goldsight.config import PROJECT_ROOT
from goldsight.dataset import load_dataset
from goldsight.magnitude.ablation import FEATURE_SETS
from goldsight.magnitude.baselines import PersistenceBaseline, PersistencePlusHourBaseline
from goldsight.magnitude.evaluation import evaluate_binary
from goldsight.magnitude.models import BinaryModel, make_lightgbm_binary
from goldsight.magnitude.target import binarize, notable_threshold
from goldsight.models import tracking
from goldsight.models.walk_forward import walk_forward_folds
from goldsight.split import assert_no_holdout, split_train_test

RADAR_FEATURES: list[str] = FEATURE_SETS["volatilité + heure"]
MODEL_PARAMS: dict[str, Any] = {"num_leaves": 7, "n_estimators": 500}
VAL_YEARS: tuple[int, ...] = (2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025)
PERSISTENCE_FEATURE = "atr_14_pct"
MODEL_PATH = PROJECT_ROOT / "models_store" / "radar.joblib"
EXPERIMENT = "goldsight-radar"
EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_platt(p_raw: np.ndarray, y: np.ndarray) -> LogisticRegression:
    return LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p_raw), y)


@dataclass
class RadarModel:
    """Tout ce qu'il faut pour prédire en direct, versionné."""

    version: str
    features: list[str]
    threshold: float
    classifier: BinaryModel
    platt: LogisticRegression | None  # None : sortie brute déjà calibrée (vérifiée)
    persistence: PersistenceBaseline
    persistence_hour: PersistencePlusHourBaseline
    trained_until: str
    validation: dict[str, Any] = field(default_factory=dict)

    def predict(self, rows: pd.DataFrame) -> dict[str, np.ndarray]:
        """Probabilités pour des lignes de features (calibrée, brute, baselines)."""
        if rows[self.features].isna().any().any():
            raise ValueError("Features incomplètes : historique insuffisant.")
        p_raw = self.classifier.predict_proba_notable(rows[self.features])
        p_cal = p_raw if self.platt is None else self.platt.predict_proba(_logit(p_raw))[:, 1]
        return {
            "p_notable": p_cal,
            "p_raw": p_raw,
            "p_persistence": self.persistence.predict_proba_notable(rows),
            "p_persistence_hour": self.persistence_hour.predict_proba_notable(rows),
        }

    def save(self, path: Path = MODEL_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path


def load_model(path: Path = MODEL_PATH) -> RadarModel:
    model = joblib.load(path)
    if not isinstance(model, RadarModel):
        raise TypeError(f"{path} ne contient pas un RadarModel.")
    return model


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def train_radar(
    dev: pd.DataFrame,
    params: dict[str, Any] | None = None,
    val_years: tuple[int, ...] = VAL_YEARS,
) -> RadarModel:
    """Entraîne et calibre le modèle de production sur la période de développement."""
    assert_no_holdout(dev)
    params = params or MODEL_PARAMS
    train_2016_2022, _ = split_train_test(dev)
    thr = notable_threshold(train_2016_2022["move_abs"])  # 0,161 % sur les vraies données
    feats = RADAR_FEATURES

    # 1) prédictions hors échantillon, année par année (fenêtre croissante)
    oos = []
    for fold in walk_forward_folds(dev, val_years):
        y_tr = binarize(fold.train["move_abs"], thr)
        clf = make_lightgbm_binary(feats, **params).fit(fold.train[feats], y_tr)
        pers = PersistenceBaseline(PERSISTENCE_FEATURE).fit(fold.train, y_tr)
        oos.append(
            pd.DataFrame(
                {
                    "year": fold.val.index.year,
                    "y": binarize(fold.val["move_abs"], thr).to_numpy(),
                    "p_raw": clf.predict_proba_notable(fold.val[feats]),
                    "p_persistence": pers.predict_proba_notable(fold.val),
                },
                index=fold.val.index,
            )
        )
    oos_df = pd.concat(oos)

    # 2) effet de Platt mesuré honnêtement : appris sur les années passées seulement
    calibrated = []
    for year in sorted(oos_df["year"].unique())[1:]:
        past, cur = oos_df[oos_df["year"] < year], oos_df[oos_df["year"] == year]
        platt_y = fit_platt(past["p_raw"].to_numpy(), past["y"].to_numpy())
        calibrated.append(cur.assign(p_cal=platt_y.predict_proba(_logit(cur["p_raw"]))[:, 1]))
    cal_df = pd.concat(calibrated)
    validation = {
        "periode_hors_echantillon": f"{cal_df.index.min():%Y-%m} → {cal_df.index.max():%Y-%m}",
        "brut": evaluate_binary(cal_df["y"], cal_df["p_raw"]),
        "calibre": evaluate_binary(cal_df["y"], cal_df["p_cal"]),
        "persistance": evaluate_binary(cal_df["y"], cal_df["p_persistence"]),
        "par_annee_auc": {
            int(y): evaluate_binary(g["y"], g["p_cal"])["auc"] for y, g in cal_df.groupby("year")
        },
    }

    # 3) modèle final : tout le dev, calibrateur sur tout l'hors-échantillon
    y_all = binarize(dev["move_abs"], thr)
    classifier = make_lightgbm_binary(feats, **params).fit(dev[feats], y_all)
    use_platt = validation["calibre"]["ece"] < validation["brut"]["ece"]
    validation["calibration_retenue"] = "platt" if use_platt else "aucune (sortie brute calibrée)"
    platt = fit_platt(oos_df["p_raw"].to_numpy(), oos_df["y"].to_numpy()) if use_platt else None
    persistence = PersistenceBaseline(PERSISTENCE_FEATURE).fit(dev, y_all)
    persistence_hour = PersistencePlusHourBaseline(PERSISTENCE_FEATURE).fit(dev, y_all)
    version = f"radar-{datetime.now(UTC):%Y%m%d}-{_git_commit()}"
    return RadarModel(
        version=version,
        features=list(feats),
        threshold=thr,
        classifier=classifier,
        platt=platt,
        persistence=persistence,
        persistence_hour=persistence_hour,
        trained_until=str(pd.DatetimeIndex(dev["target_time"]).max()),
        validation=validation,
    )


def main() -> int:
    dev, meta = load_dataset()
    model = train_radar(dev)
    path = model.save()
    v = model.validation
    tracking.setup(experiment=EXPERIMENT)
    tracking.log_run(
        model.version,
        {
            **MODEL_PARAMS,
            "features": len(model.features),
            "threshold": model.threshold,
            "trained_until": model.trained_until,
        },
        {
            **{f"brut_{k}": x for k, x in v["brut"].items() if k != "confusion"},
            **{f"calibre_{k}": x for k, x in v["calibre"].items() if k != "confusion"},
            **{f"persistance_{k}": x for k, x in v["persistance"].items() if k != "confusion"},
        },
        {
            "stage": "production",
            "git_commit": _git_commit(),
            "raw_sha256": str(meta.get("raw_sha256", "?"))[:12],
        },
        dicts={
            "validation.json": {
                k: v[k]
                for k in ("periode_hors_echantillon", "par_annee_auc", "calibration_retenue")
            }
        },
        model=model,
    )
    print(f"Modèle {model.version} → {path}")
    print(f"Seuil notable : {model.threshold:.4%} · entraîné jusqu'au {model.trained_until}")
    print(f"Validation hors échantillon {v['periode_hors_echantillon']} :")
    for name in ("persistance", "brut", "calibre"):
        m = v[name]
        print(f"  {name:<12} AUC={m['auc']:.4f}  Brier={m['brier']:.4f}  ECE={m['ece']:.4f}")
    print("  AUC par année (calibré) :", {y: round(a, 3) for y, a in v["par_annee_auc"].items()})
    print(f"Calibration retenue : {v['calibration_retenue']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
