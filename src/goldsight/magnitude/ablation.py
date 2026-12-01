"""Ablation POST-HOC : d'où vient l'avantage sur « persistance + heure » ?

    uv run python -m goldsight.magnitude.ablation

Analyse décidée APRÈS avoir vu le verdict : elle ne modifie pas ce verdict et n'utilise que
la validation glissante DANS LE TRAIN (le dev-test n'est pas regardé). Même modèle
(logistique C=0,1), seuls les groupes de features changent.
"""

from __future__ import annotations

from functools import partial

from goldsight.config import PROJECT_ROOT
from goldsight.dataset import load_dataset
from goldsight.features.indicators import FEATURE_COLUMNS
from goldsight.magnitude.models import is_log_feature, make_logistic_binary
from goldsight.magnitude.target import DEFAULT_QUANTILE
from goldsight.magnitude.train import EXPERIMENT, _git_commit, walk_forward
from goldsight.models import tracking
from goldsight.models.walk_forward import walk_forward_folds
from goldsight.split import assert_no_holdout, split_train_test

ALL = list(FEATURE_COLUMNS)
VOL = [f for f in ALL if is_log_feature(f) or "ratio" in f]
CALENDAR = ["hour_utc", "day_of_week", "hour_sin", "hour_cos", "gap_hours"]
FEATURE_SETS: dict[str, list[str]] = {
    "toutes les features": ALL,
    "volatilité + heure, jour, trou": VOL + CALENDAR,
    "volatilité + heure": [*VOL, "hour_utc"],
    "sans aucune mesure de volatilité": [f for f in ALL if f not in VOL],
}


def main() -> int:
    dev, _ = load_dataset()
    assert_no_holdout(dev)
    train, _ = split_train_test(dev)
    folds = list(walk_forward_folds(train))
    tracking.setup(experiment=EXPERIMENT)
    lines = [
        "# Ablation post-hoc (validation glissante dans le train uniquement)",
        "",
        "Décidée après le verdict, sans effet sur lui ; dev-test non regardé. "
        "Logistique C=0,1, seuil = médiane du train de chaque pli.",
        "",
        "| Groupe de features | n | Log-loss | AUC |",
        "|---|---|---|---|",
    ]
    for name, cols in FEATURE_SETS.items():
        per_fold, m = walk_forward(
            partial(make_logistic_binary, cols, C=0.1), folds, DEFAULT_QUANTILE, cols
        )
        tracking.log_run(
            f"ablation {name}",
            {"feature_set": name, "n_features": len(cols), "C": 0.1},
            {f"wf_{k}": v for k, v in m.items()},
            {"phase": "pivot-ampleur", "stage": "ablation_posthoc", "git_commit": _git_commit()},
            fold_metrics=[{k: v for k, v in f.items() if k != "confusion"} for f in per_fold],
        )
        lines.append(f"| {name} | {len(cols)} | {m['log_loss']:.4f} | {m['auc']:.4f} |")
        print(lines[-1])
    out = PROJECT_ROOT / "reports" / "magnitude_ablation.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Écrit : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
