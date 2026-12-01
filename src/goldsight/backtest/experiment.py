"""Phase 3 : la prévision d'ampleur a-t-elle une valeur pratique, frais compris ?

    uv run goldsight-backtest

On ne connaît pas la direction (phase 2). On teste donc deux usages réalistes, posés sur des
règles directionnelles simples déclarées à l'avance (`strategies.RULES`) :

(a) FILTRE : ne trader que si le modèle prédit un mouvement notable (P(notable) > 0,5),
    comparé à « trader tout le temps », à « aléatoire de même fréquence » (même proportion
    de signaux gardés, au hasard) et à « ne rien faire » ;
(b) DIMENSIONNEMENT : taille ∝ 1 / ampleur prédite (régression de log-ampleur), comparée à
    une taille constante, à une taille ∝ 1 / ATR 14 h (persistance naïve) et à des tailles
    permutées au hasard. Effet sur le drawdown, le Sharpe, le gain net.

Garde-fous : dev uniquement (`assert_no_holdout`), prédictions toujours hors échantillon
(validation glissante 2018-2022 dans le train, puis train → dev-test une seule fois),
modèles du pivot réutilisés SANS retouche, frais = spread mesuré + swap, scénario 2× frais.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goldsight.backtest.costs import CostModel, load_spread, net_returns
from goldsight.backtest.engine import (
    mean_net_ci,
    next_entry_index,
    random_same_frequency,
    run_backtest,
    select_trades,
    summarize,
)
from goldsight.backtest.strategies import RULES
from goldsight.config import PROJECT_ROOT
from goldsight.dataset import load_dataset
from goldsight.magnitude.models import make_lightgbm_binary, make_lightgbm_regressor
from goldsight.magnitude.target import binarize, notable_threshold, regression_target
from goldsight.models import tracking
from goldsight.models.walk_forward import walk_forward_folds
from goldsight.split import assert_no_holdout, split_train_test

REPORT_DIR = PROJECT_ROOT / "reports"
EXPERIMENT = "goldsight-phase3"

# Modèles du pivot, réutilisés tels quels (config choisie en validation glissante au pivot).
CLASSIFIER_PARAMS: dict[str, Any] = {"num_leaves": 7, "n_estimators": 500}
REGRESSOR_PARAMS: dict[str, Any] = {"num_leaves": 7, "n_estimators": 500}  # non réglé
FILTER_THRESHOLD = 0.5
SENSITIVITY_THRESHOLDS = (0.4, 0.6, 0.7)
SIZE_CLIP = (0.25, 4.0)
N_RANDOM = 300
N_PERMUTATIONS = 200
N_PRIMARY_TESTS = 2 * len(RULES)  # (a) filtre + (b) dimensionnement, pour chaque règle
ALPHA = 0.05 / N_PRIMARY_TESTS  # correction de Bonferroni

VERDICT_CRITERIA = f"""\
8 tests principaux : pour chacune des 4 règles, (a) filtre P(notable) > 0,5 et
(b) dimensionnement par l'ampleur prédite. Correction pour tests multiples (Bonferroni) :
niveau α = 0,05 / 8 = {ALPHA:.4f}. Un test montre un AVANTAGE EXPLOITABLE seulement si, sur
le dev-test :
  E1. gain net total > 0 (bat « ne rien faire ») ET borne basse de l'IC {1 - ALPHA:.2%} du
      gain net moyen par trade > 0 (bootstrap en blocs hebdomadaires) ;
  E2. (a) gain net total au-dessus du quantile {1 - ALPHA:.2%} d'« aléatoire de même
      fréquence » ; (b) Sharpe au-dessus du quantile {1 - ALPHA:.2%} des tailles permutées ;
  E3. en validation glissante 2018-2022, gain net > 0 sur au moins 4 années sur 5 ;
  E4. gain net total encore > 0 avec des frais doublés.
« Avantage exploitable après frais » = au moins un test remplit E1 à E4."""


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


# --------------------------------------------------------------------------- prédictions


def fit_predict_magnitude(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    features: list[str],
    clf_params: dict[str, Any],
    reg_params: dict[str, Any],
) -> pd.DataFrame:
    """P(notable) et ampleur prédite pour `evaluation`, modèles appris sur `train` seul."""
    assert_no_holdout(train)
    assert_no_holdout(evaluation)
    if train["target_time"].max() >= evaluation.index.min():
        raise ValueError("Le train chevauche l'évaluation.")
    thr = notable_threshold(train["move_abs"])
    clf = make_lightgbm_binary(features, **clf_params).fit(
        train[features], binarize(train["move_abs"], thr)
    )
    reg = make_lightgbm_regressor(**reg_params).fit(
        train[features], regression_target(train["move_abs"])
    )
    out = evaluation.copy()
    out["p_notable"] = clf.predict_proba_notable(evaluation[features])
    out["pred_move"] = np.exp(reg.predict(evaluation[features]))
    return out


def out_of_sample(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    clf_params: dict[str, Any],
    reg_params: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    wf = pd.concat(
        [
            fit_predict_magnitude(f.train, f.val, features, clf_params, reg_params)
            for f in walk_forward_folds(train)
        ]
    )
    return {
        "validation glissante 2018-2022": wf,
        "dev-test": fit_predict_magnitude(train, test, features, clf_params, reg_params),
    }


# --------------------------------------------------------------------------- évaluations


def evaluate_rule(
    s: pd.DataFrame, rule: str, costs: CostModel, seed: int = 0, n_random: int = N_RANDOM
) -> dict[str, Any]:
    """Tous les usages d'une règle sur une période (prédictions hors échantillon)."""
    direction = RULES[rule](s)
    has_dir = direction != 0
    nxt = next_entry_index(s)
    years = max((s.index.max() - s.index.min()).days / 365.25, 1e-9)
    ln, sn = net_returns(s, costs)
    ln2, sn2 = net_returns(s, costs.scaled(2.0))
    p = s["p_notable"].to_numpy()

    def bt(take: np.ndarray, size: np.ndarray | None = None, two_x: bool = False) -> Any:
        return run_backtest(
            s,
            direction,
            take,
            *((ln2, sn2) if two_x else (ln, sn)),
            size=size,
            years=years,
            next_idx=nxt,
        )

    out: dict[str, Any] = {"years": years}

    # (a) filtre
    always = bt(has_dir)
    filt = bt(has_dir & (p > FILTER_THRESHOLD))
    calm = bt(has_dir & (p <= FILTER_THRESHOLD))
    pass_rate = float(np.mean(p[has_dir] > FILTER_THRESHOLD))
    n_filter = int(filt.metrics["n_trades"])
    rnd = random_same_frequency(
        always.trades["net"].to_numpy(), n_filter, n_sims=n_random, seed=seed
    )
    out["a"] = {
        "always": always.metrics,
        "filter": filt.metrics,
        "calm_only": calm.metrics,
        "always_2x": bt(has_dir, two_x=True).metrics,
        "filter_2x": bt(has_dir & (p > FILTER_THRESHOLD), two_x=True).metrics,
        "pass_rate": pass_rate,
        "random_trades_per_year": n_filter / years,
        "random_mean": float(rnd.mean()),
        "random_quantile": float(np.quantile(rnd, 1 - ALPHA)),
        "random_percentile": float(np.mean(rnd < filt.metrics["total_net_pct"])),
        "filter_ci": mean_net_ci(filt.trades, alpha=ALPHA),
        "filter_by_year": filt.trades["net"]
        .groupby(filt.trades.index.year)
        .sum()
        .mul(100)
        .to_dict(),
        "always_by_year": always.trades["net"]
        .groupby(always.trades.index.year)
        .sum()
        .mul(100)
        .to_dict(),
        "sensitivity": {str(t): bt(has_dir & (p > t)).metrics for t in SENSITIVITY_THRESHOLDS},
    }

    # (b) dimensionnement (sur tous les signaux de la règle)
    picked = select_trades(has_dir, nxt)

    def sizes(raw: np.ndarray) -> np.ndarray:
        base = raw / raw[picked].mean()
        clipped = np.clip(base, *SIZE_CLIP)
        return clipped / clipped[picked].mean()  # exposition moyenne = 1 sur les trades

    size_model = sizes(1 / s["pred_move"].to_numpy())
    size_persist = sizes(1 / s["atr_14_pct"].to_numpy())
    model = bt(has_dir, size_model)
    model_2x = bt(has_dir, size_model, two_x=True)
    persist = bt(has_dir, size_persist)

    rng = np.random.default_rng(seed + 1)
    unit = always.trades[["direction"]].assign(
        gross=always.trades["gross"].to_numpy(), net=always.trades["net"].to_numpy()
    )
    perm_sharpe, perm_dd = np.empty(N_PERMUTATIONS), np.empty(N_PERMUTATIONS)
    for k in range(N_PERMUTATIONS):
        sz = rng.permutation(size_model[picked])
        m = summarize(unit.assign(size=sz, gross=unit["gross"] * sz, net=unit["net"] * sz), years)
        perm_sharpe[k], perm_dd[k] = m["sharpe"], m["max_dd_pct"]
    out["b"] = {
        "constant": always.metrics,
        "model": model.metrics,
        "model_2x": model_2x.metrics,
        "persistence": persist.metrics,
        "perm_sharpe_quantile": float(np.nanquantile(perm_sharpe, 1 - ALPHA)),
        "perm_sharpe_percentile": float(np.mean(perm_sharpe < model.metrics["sharpe"])),
        "perm_dd_median": float(np.median(perm_dd)),
        "perm_dd_percentile_lower": float(np.mean(perm_dd > model.metrics["max_dd_pct"])),
        "model_ci": mean_net_ci(model.trades, alpha=ALPHA),
        "model_by_year": model.trades["net"]
        .groupby(model.trades.index.year)
        .sum()
        .mul(100)
        .to_dict(),
    }
    return out


def judge(dev_test: dict[str, Any], wf: dict[str, Any]) -> dict[str, Any]:
    """Applique les critères E1-E4 aux 8 tests principaux."""
    tests = {}
    for rule in RULES:
        a, b = dev_test[rule]["a"], dev_test[rule]["b"]
        wa, wb = wf[rule]["a"], wf[rule]["b"]
        tests[f"{rule} — (a) filtre"] = {
            "E1": a["filter"]["total_net_pct"] > 0 and a["filter_ci"][0] > 0,
            "E2": a["filter"]["total_net_pct"] > a["random_quantile"],
            "E3": sum(v > 0 for v in wa["filter_by_year"].values()) >= 4,
            "E4": a["filter_2x"]["total_net_pct"] > 0,
        }
        tests[f"{rule} — (b) dimensionnement"] = {
            "E1": b["model"]["total_net_pct"] > 0 and b["model_ci"][0] > 0,
            "E2": b["model"]["sharpe"] > b["perm_sharpe_quantile"],
            "E3": sum(v > 0 for v in wb["model_by_year"].values()) >= 4,
            "E4": b["model_2x"]["total_net_pct"] > 0,
        }
    for t in tests.values():
        t["pass"] = all(t[k] for k in ("E1", "E2", "E3", "E4"))
    return tests


# --------------------------------------------------------------------------- rapport


def _n(x: Any, fmt: str = "{:+.2f}") -> str:
    return "—" if x is None or x != x else fmt.format(x)


def write_report(s: dict[str, Any], path: Path) -> None:
    lines = [
        "# Phase 3 — Valeur pratique de la prévision d'ampleur, frais compris",
        "",
        f"_Généré le {s['created_at']} (commit `{s['git_commit']}`). Coffre-fort non touché._",
        "",
        "## Coûts",
        "",
        f"- Spread mesuré (Dukascopy, bid/ask H1, 2016 → juin 2025) : médiane "
        f"**{s['spread']['median_bps']:.2f} bps** ({s['spread']['median_usd']:.2f} $), moyenne "
        f"{s['spread']['mean_bps']:.2f} bps, 95e centile {s['spread']['p95_bps']:.2f} bps ; "
        "appliqué bougie par bougie (entrée à l'ask pour un achat, rachat à l'ask pour une vente).",
        "- Swap : 1,5 bp par rollover franchi (17 h New York), ×3 le mercredi, longs et shorts.",
        "- Scénario stressé : tous les frais ×2 (compte retail « standard »).",
        "",
        "## Correction de méthode (avant conclusion)",
        "",
        "Première exécution : « aléatoire de même fréquence » gardait au hasard la même "
        "**proportion de signaux** que le filtre. Avec une seule position à la fois, ce hasard "
        "prenait ~40 % de trades en plus que le filtre, donc payait plus de frais : le filtre le "
        "« battait » mécaniquement. L'intention déclarée étant la même fréquence de trades, "
        "l'aléatoire tire désormais **exactement le même nombre de trades** que le filtre parmi "
        "les opportunités de la règle. Aucun modèle ni réglage n'a été modifié.",
        "",
        "## Critères (déclarés avant l'exécution)",
        "",
        "```",
        VERDICT_CRITERIA,
        "```",
        "",
    ]
    for period, res in s["periods"].items():
        lines += [
            f"## (a) Filtre « mouvement notable prédit » — {period}",
            "",
            "Gains en % de nominal, cumulés sur la période ; « Brut » = avant frais. "
            "Ne rien faire = 0 trade, 0 %.",
            "",
            "| Règle | Variante | Trades/an | Brut/trade (bps) | Net/trade (bps) | Net total | "
            "Drawdown max | Sharpe |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for rule, r in res.items():
            a = r["a"]
            for label, m in (
                ("tout le temps", a["always"]),
                ("filtre notable", a["filter"]),
                ("seulement calme", a["calm_only"]),
            ):
                lines.append(
                    f"| {rule} | {label} | {m['trades_per_year']:.0f} | {_n(m.get('mean_gross_bps'))} "
                    f"| {_n(m.get('mean_net_bps'))} | {m['total_net_pct']:+.1f} % "
                    f"| {m['max_dd_pct']:.1f} % | {_n(m.get('sharpe'))} |"
                )
            lines.append(
                f"| {rule} | aléatoire, même nombre de trades | {a['random_trades_per_year']:.0f} | | "
                f"{a['random_mean'] / max(a['filter']['n_trades'], 1) * 100:+.2f} | "
                f"moy. {a['random_mean']:+.1f} % (filtre au {a['random_percentile']:.0%} centile) | | |"
            )
        lines += [
            "",
            "Sensibilité au seuil de filtre (net total) : "
            + " ; ".join(
                f"{rule} : "
                + ", ".join(
                    f"p>{t} → {m['total_net_pct']:+.1f} %" for t, m in r["a"]["sensitivity"].items()
                )
                for rule, r in res.items()
            ),
            "",
            f"## (b) Dimensionnement selon l'ampleur prédite — {period}",
            "",
            "Exposition moyenne normalisée à 1 sur les trades (comparaison à risque moyen égal).",
            "",
            "| Règle | Taille | Net total | Drawdown max | Sharpe | Écart-type/trade (bps) |",
            "|---|---|---|---|---|---|",
        ]
        for rule, r in res.items():
            b = r["b"]
            for label, m in (
                ("constante", b["constant"]),
                ("∝ 1/ATR 14 h (persistance)", b["persistence"]),
                ("∝ 1/ampleur prédite (modèle)", b["model"]),
            ):
                lines.append(
                    f"| {rule} | {label} | {m['total_net_pct']:+.1f} % | {m['max_dd_pct']:.1f} % "
                    f"| {_n(m.get('sharpe'))} | {_n(m.get('std_trade_bps'), '{:.1f}')} |"
                )
            lines.append(
                f"| {rule} | permutée au hasard | | médiane {b['perm_dd_median']:.1f} % | Sharpe modèle au "
                f"{b['perm_sharpe_percentile']:.0%} centile | |"
            )
        lines.append("")
    lines += [
        "## Verdict (dev-test)",
        "",
        "| Test | E1 | E2 | E3 | E4 | Exploitable |",
        "|---|---|---|---|---|---|",
    ]
    for name, t in s["verdict"]["tests"].items():
        ok = lambda b: "✔" if b else "✘"  # noqa: E731
        lines.append(
            f"| {name} | {ok(t['E1'])} | {ok(t['E2'])} | {ok(t['E3'])} | {ok(t['E4'])} | **{'OUI' if t['pass'] else 'NON'}** |"
        )
    lines += ["", "## Conclusion", "", s["conclusion"], ""]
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


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}{k}".replace(" ", "_").replace(">", "gt")
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, int | float | np.floating) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def _sizing_sentence(res: dict[str, Any]) -> str:
    """Constat factuel sur le dimensionnement (dev-test), sans enjoliver."""
    std_cut = np.mean(
        [
            1 - r["b"]["model"]["std_trade_bps"] / r["b"]["constant"]["std_trade_bps"]
            for r in res.values()
        ]
    )
    dd = [
        f"{rule} {r['b']['constant']['max_dd_pct']:.1f} → {r['b']['model']['max_dd_pct']:.1f} %"
        for rule, r in res.items()
    ]
    return (
        f"Le dimensionnement par l'ampleur prédite réduit bien l'écart-type par trade "
        f"(−{std_cut:.0%} en moyenne) mais ne réduit pas le drawdown de façon nette "
        f"(constante → modèle : {' ; '.join(dd)}) : avec une espérance négative, le drawdown "
        "est dicté par l'accumulation des frais, pas par la variance. Il ne rend aucune règle "
        "rentable."
    )


# --------------------------------------------------------------------------- principal


def run(
    tracking_uri: str | None = None,
    report_dir: Path = REPORT_DIR,
    loader: Callable[[], tuple[pd.DataFrame, dict[str, Any]]] = load_dataset,
    spread_loader: Callable[[], pd.Series] = load_spread,
    clf_params: dict[str, Any] | None = None,
    reg_params: dict[str, Any] | None = None,
    n_random: int = N_RANDOM,
) -> dict[str, Any]:
    dev, meta = loader()
    assert_no_holdout(dev)
    spread = spread_loader()
    if len(spread) and spread.index.max() >= pd.Timestamp(
        meta.get("holdout_start", "2025-07-01"), tz="UTC"
    ):
        raise ValueError("Le spread chargé couvre la période du coffre-fort.")
    dev = dev.assign(
        spread_entry=spread.reindex(dev.index).to_numpy(),
        spread_exit=spread.reindex(pd.DatetimeIndex(dev["target_time"])).to_numpy(),
    )
    n_missing = int(dev[["spread_entry", "spread_exit"]].isna().any(axis=1).sum())
    dev = dev.dropna(subset=["spread_entry", "spread_exit"])
    train, test = split_train_test(dev)
    features: list[str] = list(meta["feature_columns"])

    preds = out_of_sample(
        train, test, features, clf_params or CLASSIFIER_PARAMS, reg_params or REGRESSOR_PARAMS
    )
    costs = CostModel()
    tracking.setup(tracking_uri, experiment=EXPERIMENT)
    tags = {"phase": "3", "git_commit": _git_commit()}

    periods: dict[str, dict[str, Any]] = {}
    for period, s in preds.items():
        print(f"\n{period} : {len(s)} échantillons")
        periods[period] = {}
        for rule in RULES:
            r = evaluate_rule(s, rule, costs, n_random=n_random)
            periods[period][rule] = r
            a, b = r["a"], r["b"]
            print(
                f"  {rule:<18} tout le temps {a['always']['total_net_pct']:+7.1f} % | filtre "
                f"{a['filter']['total_net_pct']:+7.1f} % (aléatoire {a['random_mean']:+7.1f} %) | "
                f"taille modèle {b['model']['total_net_pct']:+7.1f} %, DD {b['model']['max_dd_pct']:.1f} % "
                f"vs {b['constant']['max_dd_pct']:.1f} %"
            )
            tracking.log_run(
                f"{period} {rule}",
                {"period": period, "rule": rule, **(clf_params or CLASSIFIER_PARAMS)},
                _flatten({"a": {k: v for k, v in a.items() if k != "filter_ci"}, "b": b}),
                {**tags, "stage": "backtest"},
            )

    wf_key, test_key = "validation glissante 2018-2022", "dev-test"
    tests = judge(periods[test_key], periods[wf_key])
    passing = [k for k, t in tests.items() if t["pass"]]
    dd_better = [
        rule
        for rule, r in periods[test_key].items()
        if r["b"]["model"]["max_dd_pct"] < r["b"]["constant"]["max_dd_pct"]
    ]
    if passing:
        conclusion = (
            f"**OUI** : avantage exploitable après frais pour {', '.join(passing)} (critères "
            "E1-E4, corrigés pour tests multiples). À confirmer sur le coffre-fort, une seule fois."
        )
    else:
        conclusion = (
            "**NON, pas d'avantage exploitable après frais.** Aucun des 8 tests ne remplit les "
            "critères. Le filtre « mouvement notable prédit » ne crée pas de gain : sans "
            "information sur la direction, un trade en période agitée reste un pari à espérance "
            "nulle avant frais, et négative après. " + _sizing_sentence(periods[test_key])
        )
    summary = {
        "created_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "git_commit": tags["git_commit"],
        "spread": {
            "median_bps": float(spread.median() * 1e4),
            "mean_bps": float(spread.mean() * 1e4),
            "p95_bps": float(spread.quantile(0.95) * 1e4),
            "median_usd": float((spread * dev["close"].reindex(spread.index)).dropna().median()),
            "n_samples_without_spread": n_missing,
        },
        "periods": periods,
        "verdict": {"tests": tests, "alpha": ALPHA, "dd_better_rules": dd_better},
        "exploitable": bool(passing),
        "conclusion": conclusion,
    }
    tracking.log_run(
        "verdict phase 3",
        {"alpha": ALPHA, "n_tests": N_PRIMARY_TESTS},
        {"n_tests_passing": float(len(passing))},
        {**tags, "stage": "verdict", "exploitable": str(bool(passing))},
        dicts={"verdict.json": _jsonable(tests)},
    )
    write_report(summary, report_dir / "phase3.md")
    (report_dir / "phase3.json").write_text(
        json.dumps(_jsonable(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    s = run()
    print("\n" + "=" * 72)
    for name, t in s["verdict"]["tests"].items():
        flags = " ".join(f"{k}={'✔' if t[k] else '✘'}" for k in ("E1", "E2", "E3", "E4"))
        print(f"{name:<42} {flags} → {'EXPLOITABLE' if t['pass'] else 'non'}")
    print(f"\nAvantage exploitable après frais : {'OUI' if s['exploitable'] else 'NON'}")
    print(f"Rapport : {REPORT_DIR / 'phase3.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
