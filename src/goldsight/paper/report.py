"""Rapport final du trading papier (après les 7 jours) : reports/paper.md + run MLflow.

    uv run goldsight-paper-report        # lit la base (DATABASE_URL) ; refuse avant la fin

Le verdict est calculé par la même fonction que l'API (`journal.verdict`), donc verrouillé
de la même façon : aucun rapport, aucune métrique MLflow avant la fin de la session.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from goldsight.config import DATABASE_URL, PROJECT_ROOT
from goldsight.models import tracking
from goldsight.paper import journal as pj
from goldsight.paper.sizer import EXPERIMENT
from goldsight.radar.journal import make_session_factory
from goldsight.radar.live import utc_now
from goldsight.radar.model import _git_commit

REPORT_DIR = PROJECT_ROOT / "reports"


def _f(x: Any, fmt: str = "{:+.2f}") -> str:
    return "—" if x is None or x != x else fmt.format(x)


def write_report(v: dict[str, Any], path: Path) -> None:
    c = v["config"] or {}
    checks = v.get("checks", {})
    lines = [
        "# Trading papier en direct — verdict de la session de 7 jours",
        "",
        f"_Session {v['session_id']} : {v['started_at']:%Y-%m-%d %H:%M} → "
        f"{v['ends_at']:%Y-%m-%d %H:%M} UTC · commit `{_git_commit()}` · coffre-fort non touché._",
        "",
        "## Règle (figée au lancement)",
        "",
        f"- Trade si P(notable) ≥ **{c.get('threshold', 0):.0%}**, sens = signe du rendement des "
        f"**{c.get('lookback')}** dernières bougies, sortie à T+4 h, une position à la fois.",
        f"- Taille : **{c.get('sizing')}** · spread {c.get('spread_bps')} bp · swap "
        f"{c.get('swap_bps')} bp/rollover · modèle `{c.get('model_version')}`.",
        "",
        "## Critères (déclarés avant le test)",
        "",
        "```",
        v["criteria"],
        "```",
        "",
        "## Résultats",
        "",
        "| | Valeur |",
        "|---|---|",
        f"| Décisions (bougies évaluées) | {v.get('n_decisions', 0)} |",
        f"| Trades résolus (non comptés) | {v.get('n_trades', 0)} ({v.get('n_not_counted', 0)}) |",
        f"| Taux de réussite net / brut | {_f(v.get('hit_rate_net'), '{:.1%}')} / "
        f"{_f(v.get('hit_rate_gross'), '{:.1%}')} |",
        f"| Gain brut / trade | {_f(v.get('mean_gross_bps'))} bps |",
        f"| Frais / trade | {_f(v.get('mean_cost_bps'))} bps |",
        f"| Gain net / trade | {_f(v.get('mean_net_bps'))} bps |",
        f"| **Total brut / net** | {_f(v.get('total_gross_pct'))} % / "
        f"**{_f(v.get('total_net_pct'))} %** |",
        f"| Total net, frais ×2 | {_f(v.get('total_net_2x_pct'))} % |",
        f"| Drawdown max | {_f(v.get('max_dd_pct'), '{:.2f}')} % |",
        "| Ne rien faire | 0 % |",
        f"| Aléatoire même nombre de trades : moyenne [q05 ; q95] | "
        f"{_f(v.get('random_mean_pct'))} % [{_f(v.get('random_q05_pct'))} ; "
        f"{_f(v.get('random_q95_pct'))}] |",
        f"| Centile de la règle parmi les aléatoires | {_f(v.get('random_percentile'), '{:.0%}')} |",
        "",
        "## Verdict",
        "",
        *[f"- {k} : {'✔' if ok else '✘'}" for k, ok in checks.items()],
        "",
        f"**{v['verdict'].upper()}**. {v.get('warning', '')}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    sessions = make_session_factory(DATABASE_URL)
    pj.create_tables(sessions)
    with sessions() as s:
        try:
            v = pj.verdict(s, utc_now())
        except pj.VerdictLockedError as exc:
            print(f"🔒 {exc} (fin : {exc.ends_at})", file=sys.stderr)
            return 2
    REPORT_DIR.mkdir(exist_ok=True)
    write_report(v, REPORT_DIR / "paper.md")
    slim = {k: x for k, x in v.items() if k != "curves"}
    (REPORT_DIR / "paper.json").write_text(
        json.dumps(slim, default=str, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tracking.setup(experiment=EXPERIMENT)
    metrics = {
        k: float(x)
        for k, x in slim.items()
        if isinstance(x, int | float) and not isinstance(x, bool)
    }
    tracking.log_run(
        f"paper-session-{v['session_id']}",
        v["config"] or {},
        metrics,
        {"stage": "paper-live", "verdict": v["verdict"], "git_commit": _git_commit()},
        dicts={"verdict.json": json.loads(json.dumps(slim, default=str))},
    )
    print(f"Verdict : {v['verdict'].upper()} → {REPORT_DIR / 'paper.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
