"""Pivot « ampleur » : bat-on la persistance de la volatilité ?

    uv run goldsight-train-magnitude                 # seuil = médiane du train
    uv run goldsight-train-magnitude --quantile 0.6  # autre définition de « notable »

Protocole (fixé avant de regarder les résultats) :
1. période de développement uniquement, `assert_no_holdout` à chaque entraînement ;
2. validation glissante dans le train (2018 → 2022) ; dans chaque pli, le seuil « notable »
   est la médiane des ampleurs de SON train ;
3. la baseline persistance retenue est la meilleure des mesures de `PERSISTENCE_FEATURES`
   (log-loss moyen des plis) ; idem pour la config de chaque modèle ;
4. tout est réentraîné sur le train complet puis évalué UNE fois sur le dev-test
   (2023 → juin 2025) ;
5. verdict selon `VERDICT_CRITERIA`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goldsight.config import PROJECT_ROOT
from goldsight.dataset import load_dataset
from goldsight.magnitude.baselines import (
    PERSISTENCE_FEATURES,
    HourSeasonalityBaseline,
    MajorityBaseline,
    PersistenceBaseline,
    PersistencePlusHourBaseline,
)
from goldsight.magnitude.evaluation import evaluate_binary, paired_comparison, reliability_table
from goldsight.magnitude.models import MODEL_FAMILIES
from goldsight.magnitude.target import DEFAULT_QUANTILE, binarize, notable_threshold
from goldsight.models import tracking
from goldsight.models.evaluation import week_blocks
from goldsight.models.walk_forward import Fold, walk_forward_folds
from goldsight.split import assert_no_holdout, split_train_test

REPORT_DIR = PROJECT_ROOT / "reports"
EXPERIMENT = "goldsight-magnitude"

VERDICT_CRITERIA = """\
Un modèle « bat la persistance » sur le dev-test seulement si :
  V1. AUC modèle − AUC persistance > 0, IC 95 % (bootstrap en blocs hebdo) entièrement > 0 ;
  V2. log-loss persistance − log-loss modèle > 0, IC 95 % entièrement > 0 ;
  V3. en validation glissante, log-loss du modèle < celui de la persistance sur ≥ 4 plis / 5.
Les mêmes critères sont appliqués contre « persistance + heure » (apport au-delà de la
volatilité récente ET de la saisonnalité horaire)."""

Factory = Callable[[], Any]


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def fit_predict(
    make: Factory,
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    threshold: float,
    features: Sequence[str],
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Entraîne sur `train` seul (labels binarisés avec `threshold`), prédit `evaluation`.

    Les modèles ne reçoivent QUE les colonnes de features : aucune colonne dérivée de la
    cible (move_abs, future_return, label…) ne peut être lue, même par erreur.
    """
    assert_no_holdout(train)
    assert_no_holdout(evaluation)
    if train["target_time"].max() >= evaluation.index.min():
        raise ValueError("Le train chevauche l'évaluation : découpage non chronologique.")
    cols = list(features)
    model = make().fit(train[cols], binarize(train["move_abs"], threshold))
    y_eval = binarize(evaluation["move_abs"], threshold).to_numpy()
    return model, y_eval, model.predict_proba_notable(evaluation[cols])


def walk_forward(
    make: Factory, folds: Sequence[Fold], quantile: float, features: Sequence[str]
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    per_fold = []
    for fold in folds:
        thr = notable_threshold(fold.train["move_abs"], quantile)
        _, y, p = fit_predict(make, fold.train, fold.val, thr, features)
        per_fold.append({**evaluate_binary(y, p), "threshold": thr})
    numeric = pd.DataFrame(per_fold).drop(columns=["confusion"])
    return per_fold, numeric.mean().to_dict()


def _log_wf(
    name: str,
    family: str,
    params: dict[str, Any],
    per_fold: list[dict[str, Any]],
    means: dict[str, float],
    tags: dict[str, str],
) -> None:
    tracking.log_run(
        f"{name} wf",
        {"family": family, **params},
        {f"wf_{k}": v for k, v in means.items()},
        {**tags, "stage": "walk_forward", "family": family},
        fold_metrics=[{k: v for k, v in f.items() if k != "confusion"} for f in per_fold],
    )


def verdict(
    comparison: dict[str, dict[str, float]],
    wf_model: list[dict[str, Any]],
    wf_base: list[dict[str, Any]],
) -> dict[str, Any]:
    wins = sum(m["log_loss"] < b["log_loss"] for m, b in zip(wf_model, wf_base, strict=True))
    v1 = comparison["auc"]["ci_low"] > 0
    v2 = comparison["log_loss"]["ci_low"] > 0
    v3 = wins >= 4
    return {"v1": v1, "v2": v2, "v3": v3, "wf_wins": wins, "beats": bool(v1 and v2 and v3)}


# --------------------------------------------------------------------------- rapport


def _pct(x: float) -> str:
    return "—" if x != x else f"{x:.1%}"


def _d(c: dict[str, float], pct: bool) -> str:
    if pct:
        return f"{c['delta']:+.2%} [{c['ci_low']:+.2%} ; {c['ci_high']:+.2%}]"
    return f"{c['delta']:+.4f} [{c['ci_low']:+.4f} ; {c['ci_high']:+.4f}]"


def write_report(s: dict[str, Any], path: Path) -> None:
    lines = [
        "# Pivot « ampleur » — mouvement notable vs calme sur 4 h",
        "",
        f"_Généré le {s['created_at']} (commit `{s['git_commit']}`)._",
        "",
        f"Cible : `notable` si |close(T+4h)/close(T) − 1| > seuil, seuil = quantile "
        f"{s['quantile']:.0%} des ampleurs du train = **{s['threshold']:.4%}** (recalculé dans "
        "chaque pli de la validation glissante). Train 2016 → 2022 (validation glissante 2018 → "
        "2022) · dev-test 2023 → juin 2025 · coffre-fort **non touché**.",
        "",
        f"Part de « notable » : train {s['train_notable_rate']:.1%}, dev-test "
        f"{s['test_notable_rate']:.1%}.",
        "",
        "## Critères (déclarés avant l'exécution)",
        "",
        "```",
        VERDICT_CRITERIA,
        "```",
        "",
        "## Validation glissante dans le train (moyenne des 5 plis)",
        "",
        "| Candidat | Log-loss | AUC | Accuracy | ECE |",
        "|---|---|---|---|---|",
    ]
    for r in s["walk_forward"]:
        m = r["means"]
        mark = " ✅ retenu" if r.get("selected") else ""
        lines.append(
            f"| {r['name']}{mark} | {m['log_loss']:.4f} | {m['auc']:.4f} | {_pct(m['accuracy'])} "
            f"| {m['ece']:.4f} |"
        )
    lines += [
        "",
        "## Dev-test (évalué une seule fois)",
        "",
        "| Candidat | AUC | Log-loss | Brier | Accuracy | Bal. acc. | ECE | Prédit notable |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in s["dev_test"].items():
        lines.append(
            f"| {name} | {m['auc']:.4f} | {m['log_loss']:.4f} | {m['brier']:.4f} "
            f"| {_pct(m['accuracy'])} | {_pct(m['balanced_accuracy'])} | {m['ece']:.4f} "
            f"| {_pct(m['predicted_notable_rate'])} |"
        )
    lines += ["", "## Comparaisons appariées et verdict (Δ > 0 = le modèle fait mieux)", ""]
    for name, v in s["verdicts"].items():
        lines += [f"### {name}", ""]
        for ref_key, ref_label in (
            ("persistance", s["persistence_name"]),
            ("persistance_heure", s["persistence_hour_name"]),
        ):
            c, vv = v[ref_key]["comparison"], v[ref_key]["verdict"]
            lines += [
                f"**contre {ref_label}**",
                "",
                f"- V1 ΔAUC : {_d(c['auc'], False)} → **{'OK' if vv['v1'] else 'NON'}**",
                f"- V2 Δlog-loss : {_d(c['log_loss'], False)} → **{'OK' if vv['v2'] else 'NON'}**",
                f"- V3 plis gagnés (log-loss) : {vv['wf_wins']}/5 → **{'OK' if vv['v3'] else 'NON'}**",
                f"- (info) Δaccuracy : {_d(c['accuracy'], True)}",
                f"- **Bat {ref_label} : {'OUI' if vv['beats'] else 'NON'}**",
                "",
            ]
    lines += ["## Matrices de confusion (dev-test, décision à p > 0,5)", ""]
    for name, m in s["dev_test"].items():
        (tn, fp), (fn, tp) = m["confusion"]
        lines += [
            f"**{name}**",
            "",
            "| | prédit calme | prédit notable |",
            "|---|---|---|",
            f"| vrai calme | {tn} | {fp} |",
            f"| vrai notable | {fn} | {tp} |",
            "",
        ]
    lines += ["## Calibration (dev-test) — fiabilité par déciles de probabilité", ""]
    for name, rows in s["reliability"].items():
        lines += [
            f"**{name}**",
            "",
            "| Proba moyenne prédite | Fréquence observée | n |",
            "|---|---|---|",
        ]
        lines += [
            f"| {r['p_moyenne']:.1%} | {r['frequence_observee']:.1%} | {int(r['n'])} |"
            for r in rows
        ]
        lines.append("")
    lines += ["## Conclusion", "", s["conclusion"], ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and obj != obj:
        return None
    return obj


# --------------------------------------------------------------------------- principal


def run(
    tracking_uri: str | None = None,
    report_dir: Path = REPORT_DIR,
    loader: Callable[[], tuple[pd.DataFrame, dict[str, Any]]] = load_dataset,
    quantile: float = DEFAULT_QUANTILE,
    model_families: dict[str, tuple[Callable[..., Any], list[dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    families = model_families or MODEL_FAMILIES
    dev, meta = loader()
    assert_no_holdout(dev)
    train, test = split_train_test(dev)
    features: list[str] = list(meta["feature_columns"])
    folds = list(walk_forward_folds(train))

    tracking.setup(tracking_uri, experiment=EXPERIMENT)
    tags = {
        "phase": "pivot-ampleur",
        "git_commit": _git_commit(),
        "raw_sha256": str(meta.get("raw_sha256", "?"))[:12],
        "quantile": str(quantile),
    }
    wf_rows: list[dict[str, Any]] = []

    def wf(
        name: str, family: str, make: Factory, params: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        per_fold, means = walk_forward(make, folds, quantile, features)
        _log_wf(name, family, params, per_fold, means, tags)
        row = {
            "name": name,
            "family": family,
            "params": params,
            "means": means,
            "per_fold": per_fold,
        }
        wf_rows.append(row)
        print(
            f"  {name:<44} log-loss={means['log_loss']:.4f}  AUC={means['auc']:.4f}  acc={means['accuracy']:.1%}"
        )
        return per_fold, means

    # 1) baselines
    print("Baselines (validation glissante)…")
    wf("majoritaire", "baseline", MajorityBaseline, {})
    wf("saisonnalité horaire", "baseline", HourSeasonalityBaseline, {})
    persist = {}
    for feat in PERSISTENCE_FEATURES:
        persist[feat] = wf(
            f"persistance {feat}",
            "persistance",
            partial(PersistenceBaseline, feat),
            {"feature": feat},
        )
    best_feat = min(persist, key=lambda f: persist[f][1]["log_loss"])
    next(r for r in wf_rows if r["name"] == f"persistance {best_feat}")["selected"] = True
    wf_persist = persist[best_feat][0]
    wf_ph, _ = wf(
        f"persistance {best_feat} + heure",
        "baseline",
        partial(PersistencePlusHourBaseline, best_feat),
        {"feature": best_feat},
    )

    # 2) modèles : sélection par log-loss moyen des plis
    chosen: dict[str, tuple[Factory, dict[str, Any], list[dict[str, Any]]]] = {}
    for family, (factory, grid) in families.items():
        print(f"{family} : {len(grid)} configurations…")
        results = []
        for params in grid:
            per_fold, means = wf(
                f"{family} {params}", family, partial(factory, features, **params), params
            )
            results.append((params, per_fold, means))
        params, per_fold, _ = min(results, key=lambda r: r[2]["log_loss"])
        next(r for r in wf_rows if r["name"] == f"{family} {params}")["selected"] = True
        chosen[family] = (partial(factory, features, **params), params, per_fold)

    # 3) dev-test : une seule évaluation par candidat retenu
    thr = notable_threshold(train["move_abs"], quantile)
    candidates: dict[str, tuple[Factory, dict[str, Any]]] = {
        "majoritaire": (MajorityBaseline, {}),
        "saisonnalité horaire": (HourSeasonalityBaseline, {}),
        f"persistance {best_feat}": (
            partial(PersistenceBaseline, best_feat),
            {"feature": best_feat},
        ),
        f"persistance {best_feat} + heure": (
            partial(PersistencePlusHourBaseline, best_feat),
            {"feature": best_feat},
        ),
        **{f: (make, params) for f, (make, params, _) in chosen.items()},
    }
    blocks = week_blocks(test.index)
    probs: dict[str, np.ndarray] = {}
    dev_test: dict[str, dict[str, Any]] = {}
    reliability: dict[str, list[dict[str, float]]] = {}
    y_test = None
    for name, (make, params) in candidates.items():
        model, y_test, p = fit_predict(make, train, test, thr, features)
        probs[name] = p
        m = evaluate_binary(y_test, p)
        dev_test[name] = m
        reliability[name] = (
            reliability_table(y_test, p).to_dict("records")
            if name in chosen or "persistance" in name
            else []
        )
        tracking.log_run(
            f"{name} dev-test",
            {"candidate": name, **params, "threshold": thr},
            {k: v for k, v in m.items() if k != "confusion"},
            {**tags, "stage": "dev_test"},
            dicts={"confusion.json": m["confusion"]},
            model=model if name in chosen else None,
        )
    reliability = {k: v for k, v in reliability.items() if v}
    assert y_test is not None

    p_name, ph_name = f"persistance {best_feat}", f"persistance {best_feat} + heure"
    verdicts: dict[str, dict[str, Any]] = {}
    for family, (_, params, wf_model) in chosen.items():
        entry: dict[str, Any] = {"params": params}
        for key, ref, wf_ref in (
            ("persistance", p_name, wf_persist),
            ("persistance_heure", ph_name, wf_ph),
        ):
            comp = paired_comparison(y_test, probs[family], probs[ref], blocks)
            entry[key] = {"comparison": comp, "verdict": verdict(comp, wf_model, wf_ref)}
        verdicts[family] = entry
        tracking.log_run(
            f"{family} verdict",
            {"family": family, **params},
            {
                f"{k}_{ref}_ci_low": entry[ref]["comparison"][k]["ci_low"]
                for ref in ("persistance", "persistance_heure")
                for k in ("auc", "log_loss", "accuracy")
            },
            {
                **tags,
                "stage": "verdict",
                "beats_persistence": str(entry["persistance"]["verdict"]["beats"]),
                "beats_persistence_hour": str(entry["persistance_heure"]["verdict"]["beats"]),
            },
        )

    beats_p = [f for f, v in verdicts.items() if v["persistance"]["verdict"]["beats"]]
    beats_ph = [f for f, v in verdicts.items() if v["persistance_heure"]["verdict"]["beats"]]
    if beats_p:
        conclusion = (
            f"**OUI, on bat la persistance** ({', '.join(beats_p)}) selon les trois critères. "
            + (
                f"Et on bat aussi « persistance + heure » ({', '.join(beats_ph)}) : l'apport va "
                "au-delà de la volatilité récente et de la saisonnalité horaire."
                if beats_ph
                else "Mais on ne bat PAS « persistance + heure » : l'avantage s'explique par la "
                "saisonnalité horaire, pas par une information supplémentaire."
            )
            + " Prédire l'ampleur ne dit rien du sens : la valeur pratique (taille de position, "
            "stop, choix de ne pas trader) reste à démontrer en backtest."
        )
    else:
        conclusion = (
            "**NON, on ne bat pas la persistance** de façon fiable : la volatilité récente "
            "contient déjà l'information que les modèles exploitent."
        )

    summary = {
        "created_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "git_commit": tags["git_commit"],
        "quantile": quantile,
        "threshold": thr,
        "train_notable_rate": float(binarize(train["move_abs"], thr).mean()),
        "test_notable_rate": float(y_test.mean()),
        "persistence_name": p_name,
        "persistence_hour_name": ph_name,
        "walk_forward": [{k: v for k, v in r.items() if k != "per_fold"} for r in wf_rows],
        "dev_test": dev_test,
        "reliability": reliability,
        "verdicts": verdicts,
        "beats_persistence": bool(beats_p),
        "beats_persistence_hour": bool(beats_ph),
        "conclusion": conclusion,
    }
    write_report(summary, report_dir / "magnitude.md")
    (report_dir / "magnitude.json").write_text(
        json.dumps(_jsonable(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pivot ampleur : bat-on la persistance ?")
    parser.add_argument("--quantile", type=float, default=DEFAULT_QUANTILE)
    args = parser.parse_args(argv)
    s = run(quantile=args.quantile)
    print("\n" + "=" * 72)
    print(f"Seuil notable = {s['threshold']:.4%} · persistance retenue : {s['persistence_name']}")
    for f, v in s["verdicts"].items():
        for key, label in (
            ("persistance", "persistance"),
            ("persistance_heure", "persistance+heure"),
        ):
            vv = v[key]["verdict"]
            print(
                f"{f:<11} vs {label:<18} V1={'✔' if vv['v1'] else '✘'} V2={'✔' if vv['v2'] else '✘'} "
                f"V3={'✔' if vv['v3'] else '✘'} ({vv['wf_wins']}/5) → {'BAT' if vv['beats'] else 'NE BAT PAS'}"
            )
    print(f"\nRapport : {REPORT_DIR / 'magnitude.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
