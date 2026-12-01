"""Phase 2 : baselines, régression logistique, LightGBM — validation glissante + dev-test.

    uv run goldsight-train

Protocole (fixé avant de regarder les résultats) :
1. tout se passe dans la période de développement ; `assert_no_holdout` est appelé à
   chaque entraînement ;
2. pour chaque famille de modèles, chaque configuration de la petite grille déclarée dans
   `estimators.py` est évaluée en **validation glissante dans le train** (2018 → 2022) ;
3. la configuration retenue est celle qui minimise le **log-loss moyen** des plis (règle de
   score propre, adaptée à la calibration de la phase 3) ;
4. elle est réentraînée sur tout le train puis évaluée **une seule fois** sur le dev-test
   (2023 → juin 2025). Le dev-test ne sert jamais à choisir quoi que ce soit ;
5. verdict selon les critères `VERDICT_CRITERIA` ci-dessous.
"""

from __future__ import annotations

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
from goldsight.models import tracking
from goldsight.models.baselines import BASELINES
from goldsight.models.estimators import MODEL_FAMILIES
from goldsight.models.evaluation import (
    EvalResult,
    block_bootstrap_ci,
    week_blocks,
)
from goldsight.models.walk_forward import (
    Fold,
    fit_and_evaluate,
    majority_class,
    mean_metrics,
    run_walk_forward,
)
from goldsight.split import assert_no_holdout, split_train_test

REPORT_DIR = PROJECT_ROOT / "reports"

VERDICT_CRITERIA = """\
Un modèle « bat les baselines » sur le dev-test seulement si les TROIS conditions tiennent :
  C1. accuracy > classe majoritaire, avec IC 95 % (bootstrap en blocs hebdo) de l'écart > 0 ;
  C2. accuracy des signaux non-neutres > celle de la meilleure baseline, IC 95 % de l'écart > 0 ;
  C3. log-loss < celui de la climatologie (prédire toujours les fréquences du train).
Et en validation glissante, il doit battre la classe majoritaire sur au moins 4 plis sur 5."""


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


# --------------------------------------------------------------------------- étapes


def select_config(
    family: str,
    factory: Callable[..., Any],
    grid: Sequence[dict[str, Any]],
    train: pd.DataFrame,
    features: Sequence[str],
    tags: dict[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validation glissante de chaque config ; renvoie la meilleure (log-loss moyen)."""
    rows = []
    for params in grid:
        results = run_walk_forward(partial(factory, features, **params), train, features)
        means = mean_metrics(results)
        wins = sum(r.metrics["skill_vs_majority"] > 0 for _, r in results)
        means["folds_beating_majority"] = float(wins)
        tracking.log_run(
            f"{family} wf {params}",
            {"family": family, **params},
            {f"wf_{k}": v for k, v in means.items()},
            {**tags, "stage": "walk_forward", "family": family},
            fold_metrics=[r.metrics for _, r in results],
        )
        rows.append({"params": params, "means": means, "folds": results})
        print(
            f"  {family:<11} {params!s:<38} log-loss={means['log_loss']:.4f}  "
            f"acc={means['accuracy']:.3%}  signaux={means['signal_accuracy']:.3%}  "
            f"plis>maj={wins}/5"
        )
    best = min(rows, key=lambda r: r["means"]["log_loss"])
    return best["params"], rows


def baseline_walk_forward(
    train: pd.DataFrame, features: Sequence[str], tags: dict[str, str]
) -> dict[str, list[tuple[Fold, EvalResult]]]:
    out = {}
    for cls in BASELINES:
        results = run_walk_forward(cls, train, features)
        means = mean_metrics(results)
        tracking.log_run(
            f"baseline {cls.name} wf",
            {"family": f"baseline_{cls.name}"},
            {f"wf_{k}": v for k, v in means.items()},
            {**tags, "stage": "walk_forward", "family": "baseline"},
            fold_metrics=[r.metrics for _, r in results],
        )
        out[cls.name] = results
    return out


def paired_cis(
    test: pd.DataFrame,
    y_pred: np.ndarray,
    baseline_pred: np.ndarray,
    majority: int,
) -> dict[str, tuple[float, float]]:
    """IC 95 % (blocs hebdomadaires) des écarts modèle − baselines sur le dev-test."""
    y = test["label_code"].to_numpy()
    blocks = week_blocks(test.index)
    correct = y == y_pred
    correct_maj = y == majority

    def sig_acc(pred: np.ndarray, idx: np.ndarray) -> float:
        s = pred[idx] != 0
        return float(np.mean(y[idx][s] == pred[idx][s])) if s.any() else np.nan

    return {
        "skill_vs_majority": block_bootstrap_ci(
            lambda idx: float(np.mean(correct[idx]) - np.mean(correct_maj[idx])), blocks
        ),
        "signal_acc_vs_best_baseline": block_bootstrap_ci(
            lambda idx: sig_acc(y_pred, idx) - sig_acc(baseline_pred, idx), blocks
        ),
        "signal_accuracy": block_bootstrap_ci(lambda idx: sig_acc(y_pred, idx), blocks),
    }


# --------------------------------------------------------------------------- rapport


def _fmt(v: float, pct: bool = True) -> str:
    if v != v:
        return "—"
    return f"{v:.2%}" if pct else f"{v:.4f}"


def _ci(ci: tuple[float, float]) -> str:
    return f"[{ci[0]:+.2%} ; {ci[1]:+.2%}]"


def write_report(summary: dict[str, Any], path: Path) -> None:
    t = summary["dev_test"]
    lines = [
        "# Phase 2 — Baselines et premiers modèles",
        "",
        f"_Généré le {summary['created_at']} (commit `{summary['git_commit']}`), "
        f"seuil neutre {summary['neutral_threshold']:.4%} (provisoire), horizon 4 h._",
        "",
        "Train : 2016-01 → 2022-12 (validation glissante 2018 → 2022) · "
        "Dev-test : 2023-01 → 2025-06 · Coffre-fort : **non touché**.",
        "",
        "## Critères de verdict (déclarés avant l'exécution)",
        "",
        "```",
        VERDICT_CRITERIA,
        "```",
        "",
        "## Dev-test (évalué une seule fois par modèle)",
        "",
        "| Modèle | Accuracy | vs majoritaire | Bal. acc. | Couverture | Acc. signaux "
        "| Dir. signaux | Top 20 % | Log-loss | Brier |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in t.items():
        mt = m["metrics"]
        lines.append(
            f"| {name} | {_fmt(mt['accuracy'])} | {mt['skill_vs_majority']:+.2%} "
            f"| {_fmt(mt['balanced_accuracy'])} | {_fmt(mt['coverage'])} "
            f"| {_fmt(mt['signal_accuracy'])} | {_fmt(mt.get('signal_direction_rate', np.nan))} "
            f"| {_fmt(mt.get('signal_accuracy_top20', np.nan))} "
            f"| {_fmt(mt.get('log_loss', np.nan), False)} | {_fmt(mt.get('brier', np.nan), False)} |"
        )
    clim = next(iter(t.values()))["metrics"]
    lines += [
        "",
        f"Climatologie (fréquences du train) : log-loss {clim['climatology_log_loss']:.4f}, "
        f"Brier {clim['climatology_brier']:.4f}.",
        "",
        "**Lecture** : *Acc. signaux* = parmi les prédictions hausse/baisse, part où la vraie "
        "classe est la bonne (un mouvement neutre compte comme un échec). *Dir. signaux* = même "
        "chose sur le seul signe du rendement. *Top 20 %* = les 20 % de signaux les plus "
        "confiants (diagnostic fixé à l'avance, non optimisé).",
        "",
        "## Intervalles de confiance et verdict",
        "",
    ]
    for name, v in summary["verdicts"].items():
        lines += [
            f"### {name} — config retenue `{v['params']}`",
            "",
            f"- C1 accuracy − majoritaire : {v['metrics']['skill_vs_majority']:+.2%}, "
            f"IC 95 % {_ci(v['ci']['skill_vs_majority'])} → **{'OK' if v['c1'] else 'NON'}**",
            f"- C2 acc. signaux − meilleure baseline ({v['best_baseline']}, "
            f"{v['best_baseline_signal_acc']:.2%}) : IC 95 % "
            f"{_ci(v['ci']['signal_acc_vs_best_baseline'])} → **{'OK' if v['c2'] else 'NON'}**",
            f"- C3 log-loss {v['metrics']['log_loss']:.4f} vs climatologie "
            f"{v['metrics']['climatology_log_loss']:.4f} → **{'OK' if v['c3'] else 'NON'}**",
            f"- Validation glissante : bat la majoritaire sur {v['wf_wins']}/5 plis "
            f"→ **{'OK' if v['c4'] else 'NON'}**",
            f"- **Bat les baselines : {'OUI' if v['beats'] else 'NON'}**",
            "",
        ]
    lines += [
        "## Validation glissante dans le train (moyenne des 5 plis)",
        "",
        "| Famille | Config | Log-loss | Accuracy | vs majoritaire | Acc. signaux | Plis > maj. |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in summary["walk_forward"]:
        m = r["means"]
        lines.append(
            f"| {r['family']} | `{r['params']}` | {_fmt(m.get('log_loss', np.nan), False)} "
            f"| {_fmt(m['accuracy'])} | {m['skill_vs_majority']:+.2%} "
            f"| {_fmt(m['signal_accuracy'])} | {int(m.get('folds_beating_majority', 0))}/5 |"
        )
    lines += ["", "## Matrices de confusion (dev-test)", ""]
    for name, m in t.items():
        lines += [
            f"**{name}**",
            "",
            "| | prédit baisse | prédit neutre | prédit hausse |",
            "|---|---|---|---|",
        ]
        for label, row in zip(
            ("vrai baisse", "vrai neutre", "vrai hausse"), m["confusion"], strict=True
        ):
            lines.append(f"| {label} | " + " | ".join(str(int(x)) for x in row) + " |")
        lines.append("")
    lines += ["## Conclusion", "", summary["conclusion"], ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- principal


def run(
    tracking_uri: str | None = None,
    report_dir: Path = REPORT_DIR,
    loader: Callable[[], tuple[pd.DataFrame, dict[str, Any]]] = load_dataset,
) -> dict[str, Any]:
    dev, meta = loader()
    assert_no_holdout(dev)
    train, test = split_train_test(dev)
    features: list[str] = list(meta["feature_columns"])  # type: ignore[arg-type]

    tracking.setup(tracking_uri)
    tags = {
        "phase": "2",
        "git_commit": _git_commit(),
        "raw_sha256": str(meta.get("raw_sha256", "?"))[:12],
        "neutral_threshold": str(meta["neutral_threshold"]),
    }
    maj = majority_class(train["label_code"])
    print(f"Train {len(train)} · dev-test {len(test)} · classe majoritaire du train : {maj:+d}")

    # 1) baselines : validation glissante + dev-test
    print("\nBaselines (validation glissante)…")
    base_wf = baseline_walk_forward(train, features, tags)
    dev_test: dict[str, dict[str, Any]] = {}
    preds: dict[str, np.ndarray] = {}
    for cls in BASELINES:
        res = fit_and_evaluate(cls(), train, test, features)
        preds[cls.name] = res.extras["y_pred"]  # type: ignore[assignment]
        dev_test[f"baseline {cls.name}"] = {
            "metrics": res.metrics,
            "confusion": res.confusion.tolist(),
        }
        tracking.log_run(
            f"baseline {cls.name} dev-test",
            {"family": f"baseline_{cls.name}"},
            res.metrics,
            {**tags, "stage": "dev_test", "family": "baseline"},
            dicts={"confusion.json": res.confusion.tolist()},
        )

    best_baseline = max(
        BASELINES, key=lambda c: dev_test[f"baseline {c.name}"]["metrics"]["signal_accuracy"]
    ).name

    # 2) modèles : sélection en validation glissante, puis UNE évaluation dev-test
    wf_rows: list[dict[str, Any]] = []
    for name, results in base_wf.items():
        wf_rows.append(
            {
                "family": f"baseline {name}",
                "params": {},
                "means": {
                    **mean_metrics(results),
                    "folds_beating_majority": float(
                        sum(r.metrics["skill_vs_majority"] > 0 for _, r in results)
                    ),
                },
            }
        )
    verdicts: dict[str, dict[str, Any]] = {}
    for family, (factory, grid) in MODEL_FAMILIES.items():
        print(f"\n{family} : validation glissante de {len(grid)} configurations…")
        best_params, rows = select_config(family, factory, grid, train, features, tags)
        wf_rows += [{"family": family, "params": r["params"], "means": r["means"]} for r in rows]
        best_row = next(r for r in rows if r["params"] == best_params)

        res = fit_and_evaluate(factory(features, **best_params), train, test, features)
        y_pred: np.ndarray = res.extras["y_pred"]  # type: ignore[assignment]
        cis = paired_cis(test, y_pred, preds[best_baseline], maj)
        m = res.metrics
        v = {
            "params": best_params,
            "metrics": m,
            "ci": cis,
            "best_baseline": best_baseline,
            "best_baseline_signal_acc": dev_test[f"baseline {best_baseline}"]["metrics"][
                "signal_accuracy"
            ],
            "wf_wins": int(best_row["means"]["folds_beating_majority"]),
            "c1": cis["skill_vs_majority"][0] > 0,
            "c2": cis["signal_acc_vs_best_baseline"][0] > 0,
            "c3": m["log_loss"] < m["climatology_log_loss"],
        }
        v["c4"] = v["wf_wins"] >= 4
        v["beats"] = bool(v["c1"] and v["c2"] and v["c3"] and v["c4"])
        verdicts[family] = v
        dev_test[family] = {"metrics": m, "confusion": res.confusion.tolist()}
        tracking.log_run(
            f"{family} dev-test",
            {"family": family, **best_params},
            {**m, **{f"ci_low_{k}": c[0] for k, c in cis.items()}},
            {**tags, "stage": "dev_test", "family": family, "beats_baselines": str(v["beats"])},
            dicts={"confusion.json": res.confusion.tolist(), "verdict.json": _jsonable(v)},
            model=res.extras["model"],
        )

    any_beats = any(v["beats"] for v in verdicts.values())
    conclusion = (
        "**OUI** : au moins un modèle remplit tous les critères sur le dev-test. À confirmer "
        "en phase 3 (frais, calibration) et 4 (robustesse) avant toute conclusion."
        if any_beats
        else "**NON** : aucun modèle ne remplit tous les critères. Sur des données jamais vues, "
        "on ne bat pas de façon fiable les baselines simples. C'est un résultat honnête et "
        "attendu (CLAUDE.md §0) ; on ne l'a pas forcé en multipliant les essais sur le dev-test."
    )
    summary = {
        "created_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "git_commit": tags["git_commit"],
        "neutral_threshold": float(meta["neutral_threshold"]),  # type: ignore[arg-type]
        "majority_class": maj,
        "dev_test": dev_test,
        "walk_forward": wf_rows,
        "verdicts": verdicts,
        "beats_baselines": any_beats,
        "conclusion": conclusion,
    }
    write_report(summary, report_dir / "phase2.md")
    (report_dir / "phase2.json").write_text(
        json.dumps(_jsonable(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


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


def main() -> int:
    summary = run()
    print("\n" + "=" * 70)
    for name, v in summary["verdicts"].items():
        print(
            f"{name:<11} C1={'✔' if v['c1'] else '✘'} C2={'✔' if v['c2'] else '✘'} "
            f"C3={'✔' if v['c3'] else '✘'} WF={'✔' if v['c4'] else '✘'}  → "
            f"{'BAT' if v['beats'] else 'NE BAT PAS'} les baselines"
        )
    print(f"\nRapport : {REPORT_DIR / 'phase2.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
