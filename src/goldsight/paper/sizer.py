"""Ampleur prédite pour les options de taille « selon la volatilité » du trading papier.

    uv run goldsight-train-paper-sizer      # → models_store/paper_sizer.joblib + MLflow

Même modèle que l'usage (b) de la phase 3 : LightGBM régressant log(|rendement 4 h|) sur
les 18 features « volatilité + heure » du radar (7 feuilles, 500 arbres, non réglé).
- Validation hors échantillon annuelle (fenêtre croissante, 2019 → juin 2025) : corrélation
  de rang prédiction / ampleur réalisée, comparée à la persistance (ATR 14 h).
- `reference` = médiane des ampleurs prédites HORS ÉCHANTILLON : la taille 1 correspond à
  une ampleur prédite « typique ».
- Modèle final entraîné sur toute la période de développement. Coffre-fort jamais lu.
Ce modèle ne sert QU'À dimensionner ; il ne décide ni du sens ni de l'entrée.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from goldsight.dataset import load_dataset
from goldsight.magnitude.models import make_lightgbm_regressor
from goldsight.magnitude.target import regression_target
from goldsight.models import tracking
from goldsight.models.walk_forward import walk_forward_folds
from goldsight.radar.model import MODEL_PATH, RADAR_FEATURES, _git_commit
from goldsight.split import assert_no_holdout

SIZER_PARAMS: dict[str, Any] = {"num_leaves": 7, "n_estimators": 500}
VAL_YEARS: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024, 2025)
EXPERIMENT = "goldsight-paper"


def sizer_path(radar_model_path: Path = MODEL_PATH) -> Path:
    """À côté du modèle radar (même dossier monté dans Docker)."""
    return radar_model_path.parent / "paper_sizer.joblib"


@dataclass
class VolSizer:
    version: str
    features: list[str]
    regressor: Any
    reference: float  # ampleur prédite typique (médiane hors échantillon)
    validation: dict[str, Any] = field(default_factory=dict)

    def predict_move(self, rows: pd.DataFrame) -> np.ndarray:
        if rows[self.features].isna().any().any():
            raise ValueError("Features incomplètes : historique insuffisant.")
        return np.exp(self.regressor.predict(rows[self.features]))

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path


def load_sizer(path: Path) -> VolSizer | None:
    """None si le fichier n'existe pas (la taille fixe fonctionne sans lui)."""
    if not path.exists():
        return None
    sizer = joblib.load(path)
    if not isinstance(sizer, VolSizer):
        raise TypeError(f"{path} ne contient pas un VolSizer.")
    return sizer


def _spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def train_sizer(
    dev: pd.DataFrame,
    params: dict[str, Any] | None = None,
    val_years: tuple[int, ...] = VAL_YEARS,
) -> VolSizer:
    assert_no_holdout(dev)
    params = params or SIZER_PARAMS
    feats = list(RADAR_FEATURES)
    oos = []
    for fold in walk_forward_folds(dev, val_years):
        reg = make_lightgbm_regressor(**params).fit(
            fold.train[feats], regression_target(fold.train["move_abs"])
        )
        oos.append(
            pd.DataFrame(
                {
                    "pred": np.exp(reg.predict(fold.val[feats])),
                    "move": fold.val["move_abs"].to_numpy(),
                    "atr": fold.val["atr_14_pct"].to_numpy(),
                },
                index=fold.val.index,
            )
        )
    o = pd.concat(oos)
    validation = {
        "periode_hors_echantillon": f"{o.index.min():%Y-%m} → {o.index.max():%Y-%m}",
        "spearman_modele": _spearman(o["pred"], o["move"]),
        "spearman_persistance_atr14": _spearman(o["atr"], o["move"]),
        "reference_mediane_pct": float(o["pred"].median() * 100),
    }
    reg = make_lightgbm_regressor(**params).fit(dev[feats], regression_target(dev["move_abs"]))
    return VolSizer(
        version=f"sizer-{datetime.now(UTC):%Y%m%d}-{_git_commit()}",
        features=feats,
        regressor=reg,
        reference=float(o["pred"].median()),
        validation=validation,
    )


def main() -> int:
    dev, meta = load_dataset()
    sizer = train_sizer(dev)
    path = sizer.save(sizer_path())
    v = sizer.validation
    tracking.setup(experiment=EXPERIMENT)
    tracking.log_run(
        sizer.version,
        {**SIZER_PARAMS, "features": len(sizer.features), "cible": "log |rendement 4 h|"},
        {k: x for k, x in v.items() if isinstance(x, float)},
        {
            "stage": "paper-sizer",
            "git_commit": _git_commit(),
            "raw_sha256": str(meta.get("raw_sha256", "?"))[:12],
        },
        model=sizer,
    )
    print(f"Ampleur prédite {sizer.version} → {path}")
    print(f"Hors échantillon {v['periode_hors_echantillon']} :")
    print(f"  Spearman modèle      {v['spearman_modele']:.3f}")
    print(f"  Spearman persistance {v['spearman_persistance_atr14']:.3f}")
    print(f"  Ampleur typique (référence de taille) : {v['reference_mediane_pct']:.3f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
