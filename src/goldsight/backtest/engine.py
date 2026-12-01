"""Moteur de backtest : une position à la fois, entrée à T, sortie à T+4 h, frais compris.

Règles :
- une seule position ouverte : après une entrée à T, la prochaine entrée possible est la
  première bougie T' >= T+4 h (la position est close à la clôture de T+4 h, et la décision
  suivante se prend à la clôture de T') ; pas d'empilement de positions qui se chevauchent ;
- le P&L est exprimé en rendement sur un nominal fixe (taille 1), additionné (pas de
  capitalisation) : les tailles variables de l'usage (b) multiplient ce rendement ;
- « ne rien faire » = 0 trade, 0 gain, 0 drawdown : c'est la référence à battre.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from goldsight.models.evaluation import block_bootstrap_ci, week_blocks


def next_entry_index(samples: pd.DataFrame) -> np.ndarray:
    """Pour chaque ligne i, indice de la première ligne dont T >= target_time[i]."""
    idx = samples.index.to_numpy()
    tgt = pd.DatetimeIndex(samples["target_time"]).to_numpy()
    return np.searchsorted(idx, tgt, side="left")


def select_trades(take: np.ndarray, next_idx: np.ndarray) -> np.ndarray:
    """Indices des trades effectivement pris (pas de chevauchement)."""
    want = take.tolist()
    nxt = next_idx.tolist()
    out: list[int] = []
    i, n = 0, len(want)
    while i < n:
        if want[i]:
            out.append(i)
            i = nxt[i]
        else:
            i += 1
    return np.asarray(out, dtype=int)


def max_drawdown(pnl: np.ndarray) -> float:
    """Plus forte baisse de la courbe de gains cumulés depuis un sommet (≥ 0)."""
    if len(pnl) == 0:
        return 0.0
    curve = np.concatenate([[0.0], np.cumsum(pnl)])
    return float(np.max(np.maximum.accumulate(curve) - curve))


def worst_losing_streak(pnl: np.ndarray) -> int:
    worst = cur = 0
    for x in pnl:
        cur = cur + 1 if x < 0 else 0
        worst = max(worst, cur)
    return worst


@dataclass
class BacktestResult:
    trades: pd.DataFrame  # une ligne par trade : direction, taille, brut, net
    metrics: dict[str, float]


def run_backtest(
    samples: pd.DataFrame,
    direction: np.ndarray,
    take: np.ndarray,
    long_net: np.ndarray,
    short_net: np.ndarray,
    size: np.ndarray | None = None,
    years: float | None = None,
    next_idx: np.ndarray | None = None,
) -> BacktestResult:
    """Simule une stratégie. `direction` ∈ {-1, 0, 1} ; `take` = filtre booléen ; `size` ≥ 0."""
    direction = np.asarray(direction, dtype=int)
    take = np.asarray(take, dtype=bool) & (direction != 0)
    nxt = next_entry_index(samples) if next_idx is None else next_idx
    picked = select_trades(take, nxt)
    d = direction[picked]
    sz = np.ones(len(picked)) if size is None else np.asarray(size, dtype=float)[picked]
    gross = d * samples["future_return"].to_numpy()[picked]
    net = np.where(d == 1, long_net[picked], short_net[picked])
    trades = pd.DataFrame(
        {"direction": d, "size": sz, "gross": gross * sz, "net": net * sz},
        index=samples.index[picked],
    )
    span = years or max((samples.index.max() - samples.index.min()).days / 365.25, 1e-9)
    return BacktestResult(trades, summarize(trades, span))


def summarize(trades: pd.DataFrame, years: float) -> dict[str, float]:
    net = trades["net"].to_numpy()
    n = len(net)
    if n == 0:
        return {"n_trades": 0.0, "trades_per_year": 0.0, "total_net_pct": 0.0, "max_dd_pct": 0.0}
    per_year = n / years
    std = float(np.std(net, ddof=1)) if n > 1 else float("nan")
    total = float(net.sum())
    dd = max_drawdown(net)
    return {
        "n_trades": float(n),
        "trades_per_year": per_year,
        "hit_rate": float(np.mean(net > 0)),
        "mean_gross_bps": float(trades["gross"].mean() * 1e4),
        "mean_net_bps": float(net.mean() * 1e4),
        "mean_cost_bps": float((trades["gross"] - trades["net"]).mean() * 1e4),
        "total_net_pct": total * 100,
        "sharpe": float(net.mean() / std * np.sqrt(per_year)) if std and std > 0 else float("nan"),
        "max_dd_pct": dd * 100,
        "calmar": total / dd if dd > 0 else float("nan"),
        "std_trade_bps": std * 1e4,
        "worst_losing_streak": float(worst_losing_streak(net)),
    }


def mean_net_ci(
    trades: pd.DataFrame, alpha: float = 0.05, n_boot: int = 1000
) -> tuple[float, float]:
    """IC du gain net moyen par trade (bps), bootstrap en blocs hebdomadaires."""
    if len(trades) < 10:
        return (float("nan"), float("nan"))
    net = trades["net"].to_numpy() * 1e4
    lo, hi = block_bootstrap_ci(
        lambda i: float(net[i].mean()), week_blocks(trades.index), n_boot=n_boot, alpha=alpha
    )
    return lo, hi


def random_same_frequency(
    opportunity_net: np.ndarray,
    n_trades: int,
    n_sims: int = 300,
    seed: int = 0,
) -> np.ndarray:
    """Gains nets totaux (%) de stratégies ALÉATOIRES prenant EXACTEMENT `n_trades` trades,
    tirés au hasard parmi les opportunités de la même règle (les trades non chevauchants de
    « trader tout le temps »). Même règle, mêmes frais, même nombre de trades : seule la
    sélection des moments diffère.

    NB : on égalise le nombre de TRADES, pas la proportion de signaux gardés. Avec une seule
    position à la fois, un filtre aléatoire gardant 63 % des signaux prend presque autant de
    trades que « tout le temps » (il retrouve vite un signal), donc paie beaucoup plus de
    frais : la comparaison serait biaisée en faveur de tout filtre sélectif.
    """
    rng = np.random.default_rng(seed)
    net = np.asarray(opportunity_net, dtype=float)
    k = min(int(n_trades), len(net))
    totals = np.empty(n_sims)
    for i in range(n_sims):
        totals[i] = net[rng.choice(len(net), size=k, replace=False)].sum() * 100
    return totals
