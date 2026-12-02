"""Journal du trading papier (PostgreSQL via SQLAlchemy), résolution à T+4 h, verdict 7 jours.

Une ligne `paper_decisions` par bougie close évaluée pendant une session, qu'il y ait trade
ou non : la règle est appliquée à TOUTES les bougies, ce qui donne à la fois les trades
pris (`taken`) et les « opportunités » dont on a besoin pour la comparaison honnête avec un
aléatoire au même nombre de trades. Toutes les lignes sont résolues avec le vrai close de
T+4 h (P&L hypothétique pour les bougies non tradées).

Garde-fous (mêmes principes que le radar, qui n'est pas modifié) :
- jamais de décision antérieure au direct (`LIVE_START`, donc jamais sur le coffre-fort) ;
- jamais de décision tardive : la bougie doit être close depuis moins de `MAX_DECISION_LAG`
  (une décision rattrapée au redémarrage est acceptée dans cette limite, comme le radar) ;
- configuration de la règle FIGÉE dans la session au lancement ;
- bougie T+4 h absente (pause, week-end, férié) → `non_comptee`, comme à l'entraînement ;
- verdict verrouillé jusqu'à la fin des 7 jours ; le journal reste consultable en direct.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from goldsight.backtest.engine import max_drawdown, select_trades
from goldsight.paper.rules import (
    PaperConfig,
    direction_from,
    position_size,
    trade_cost,
    trend_return,
)
from goldsight.radar.journal import (
    BAR,
    GIVE_UP_AFTER,
    LIVE_START,
    RESOLVE_DELAY,
    TEST_DURATION,
    _db,
    _utc,
)
from goldsight.radar.live import BarProvider, Snapshot

MAX_DECISION_LAG = timedelta(hours=1)
EN_ATTENTE, RESOLUE, NON_COMPTEE = "en_attente", "resolue", "non_comptee"
SKIP_FILTER, SKIP_NO_TREND, SKIP_OPEN = "sous_le_seuil", "pas_de_tendance", "position_ouverte"
N_RANDOM = 2000
MIN_TRADES = 30
RANDOM_QUANTILE = 0.95

VERDICT_CRITERIA = f"""\
Critères déclarés AVANT le test (sur les trades résolus de la session de 7 jours) :
  P1. gain net total > 0 (bat « ne rien faire ») ;
  P2. gain net total > quantile {RANDOM_QUANTILE:.0%} de {N_RANDOM} stratégies ALÉATOIRES prenant
      exactement le même nombre de trades parmi les opportunités de la même règle
      (même sens, mêmes frais : seul le choix des moments diffère) ;
  P3. gain net total encore > 0 avec des frais doublés ;
  P4. au moins {MIN_TRADES} trades résolus (sinon : échantillon insuffisant).
Verdict « favorable » seulement si P1 à P4 tiennent. Même favorable, 7 jours ne prouvent
rien : la phase 3 (2018 → juin 2025) n'a trouvé AUCUN avantage après frais ; pas d'argent
réel (CLAUDE.md §9)."""


class PaperBase(DeclarativeBase):
    pass


class PaperSession(PaperBase):
    __tablename__ = "paper_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime)
    ends_at: Mapped[datetime] = mapped_column(DateTime)
    threshold: Mapped[float] = mapped_column(Float)
    lookback: Mapped[int] = mapped_column(Integer)
    sizing: Mapped[str] = mapped_column(String(32))
    spread_bps: Mapped[float] = mapped_column(Float)
    swap_bps: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(64))
    sizer_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    sizer_reference: Mapped[float | None] = mapped_column(Float, nullable=True)

    def config(self) -> PaperConfig:
        return PaperConfig(
            threshold=self.threshold,
            lookback=self.lookback,
            sizing=self.sizing,  # type: ignore[arg-type]
            spread_bps=self.spread_bps,
            swap_bps=self.swap_bps,
        )


class PaperDecision(PaperBase):
    __tablename__ = "paper_decisions"
    __table_args__ = (UniqueConstraint("session_id", "bar_time"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("paper_sessions.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    bar_time: Mapped[datetime] = mapped_column(DateTime, index=True)
    target_time: Mapped[datetime] = mapped_column(DateTime, index=True)
    price_entry: Mapped[float] = mapped_column(Float)
    p_notable: Mapped[float] = mapped_column(Float)
    trend: Mapped[float | None] = mapped_column(Float, nullable=True)
    direction: Mapped[int] = mapped_column(Integer)  # +1 achat, -1 vente, 0 rien
    pred_move: Mapped[float | None] = mapped_column(Float, nullable=True)
    size: Mapped[float] = mapped_column(Float)
    taken: Mapped[bool] = mapped_column(Boolean, index=True)
    skip_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    cost: Mapped[float] = mapped_column(Float)  # frais d'un aller-retour (rendement, taille 1)
    status: Mapped[str] = mapped_column(String(16), default=EN_ATTENTE, index=True)
    price_exit: Mapped[float | None] = mapped_column(Float, nullable=True)
    pnl_gross: Mapped[float | None] = mapped_column(Float, nullable=True)  # × taille
    pnl_net: Mapped[float | None] = mapped_column(Float, nullable=True)  # × taille
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "created_at": _utc(self.created_at),
            "bar_time": _utc(self.bar_time),
            "target_time": _utc(self.target_time),
            "price_entry": self.price_entry,
            "p_notable": self.p_notable,
            "trend": self.trend,
            "direction": self.direction,
            "pred_move": self.pred_move,
            "size": self.size,
            "taken": self.taken,
            "skip_reason": self.skip_reason,
            "cost": self.cost,
            "status": self.status,
            "price_exit": self.price_exit,
            "pnl_gross": self.pnl_gross,
            "pnl_net": self.pnl_net,
            "resolved_at": _utc(self.resolved_at),
        }


class PaperError(ValueError):
    pass


class VerdictLockedError(PermissionError):
    def __init__(self, ends_at: datetime | None) -> None:
        super().__init__("Verdict du trading papier verrouillé jusqu'à la fin des 7 jours.")
        self.ends_at = ends_at


def create_tables(sessions: sessionmaker[Session]) -> None:
    """Crée les tables du trading papier (n'affecte pas celles du radar)."""
    PaperBase.metadata.create_all(sessions.kw["bind"])


# --------------------------------------------------------------------------- sessions


@dataclass(frozen=True)
class SessionStatus:
    running: bool
    started_at: datetime | None
    ends_at: datetime | None
    day: int | None
    days_left: int | None
    locked: bool
    config: dict[str, Any] | None


def current_session(s: Session) -> PaperSession | None:
    return s.scalar(select(PaperSession).order_by(PaperSession.started_at.desc()).limit(1))


def start_session(
    s: Session,
    now: datetime,
    config: PaperConfig,
    model_version: str,
    sizer_version: str | None = None,
    sizer_reference: float | None = None,
) -> PaperSession:
    cur = current_session(s)
    if cur is not None and now < _utc(cur.ends_at):
        raise PaperError("Une session de trading papier est déjà en cours.")
    if config.sizing != "fixe" and sizer_reference is None:
        raise PaperError(
            "Taille selon la volatilité impossible : lancer d'abord goldsight-train-paper-sizer."
        )
    sess = PaperSession(
        started_at=_db(now),
        ends_at=_db(now + TEST_DURATION),
        model_version=model_version,
        sizer_version=sizer_version if config.sizing != "fixe" else None,
        sizer_reference=sizer_reference if config.sizing != "fixe" else None,
        **config.as_dict(),
    )
    s.add(sess)
    s.commit()
    return sess


def session_status(s: Session, now: datetime) -> SessionStatus:
    cur = current_session(s)
    if cur is None:
        return SessionStatus(False, None, None, None, None, True, None)
    start, end = _utc(cur.started_at), _utc(cur.ends_at)
    assert start is not None and end is not None
    running = now < end
    day = min(int((now - start) / timedelta(days=1)) + 1, 7)
    left = max(int(np.ceil((end - now) / timedelta(days=1))), 0)
    cfg = {**cur.config().as_dict(), "model_version": cur.model_version}
    return SessionStatus(running, start, end, day, left, running, cfg)


# --------------------------------------------------------------------------- décisions


def has_open_position(s: Session, session_id: int, bar_time: datetime) -> bool:
    """Une position prise sur une bougie antérieure dont la cible est après `bar_time`
    (même règle que le moteur de la phase 3 : prochaine entrée possible à T' ≥ cible)."""
    stmt = select(PaperDecision.id).where(
        PaperDecision.session_id == session_id,
        PaperDecision.taken.is_(True),
        PaperDecision.bar_time < _db(bar_time),
        PaperDecision.target_time > _db(bar_time),
    )
    return s.scalar(stmt.limit(1)) is not None


def record_decision(
    s: Session,
    session: PaperSession,
    snap: Snapshot,
    p_notable: float,
    pred_move: float | None = None,
) -> PaperDecision:
    """Applique la règle à la dernière bougie close et journalise la décision (une par bougie)."""
    if snap.bar_time is None or snap.price is None or not snap.market_open:
        raise PaperError("Marché fermé : aucune décision.")
    start, end = _utc(session.started_at), _utc(session.ends_at)
    assert start is not None and end is not None
    if not start <= snap.now < end:
        raise PaperError("Hors de la session de trading papier.")
    bar_time = snap.bar_time.to_pydatetime()
    if bar_time < LIVE_START:
        raise PaperError("Bougie antérieure au direct (période du coffre-fort) refusée.")
    if snap.now - (bar_time + BAR) > MAX_DECISION_LAG:
        raise PaperError("Décision tardive refusée (bougie close depuis trop longtemps).")
    existing = s.scalar(
        select(PaperDecision).where(
            PaperDecision.session_id == session.id, PaperDecision.bar_time == _db(bar_time)
        )
    )
    if existing is not None:
        return existing

    cfg = session.config()
    trend = trend_return(snap.bars["close"], cfg.lookback)
    direction = direction_from(trend)
    size = position_size(cfg.sizing, pred_move, session.sizer_reference)
    skip: str | None = None
    if direction == 0:
        skip = SKIP_NO_TREND
    elif p_notable < cfg.threshold:
        skip = SKIP_FILTER
    elif has_open_position(s, session.id, bar_time):
        skip = SKIP_OPEN
    row = PaperDecision(
        session_id=session.id,
        created_at=_db(snap.now),
        bar_time=_db(bar_time),
        target_time=_db(snap.bar_time + pd.Timedelta(hours=4)),
        price_entry=snap.price,
        p_notable=float(p_notable),
        trend=trend,
        direction=direction,
        pred_move=pred_move,
        size=size,
        taken=skip is None,
        skip_reason=skip,
        cost=trade_cost(snap.bar_time, cfg.spread_bps, cfg.swap_bps),
        status=EN_ATTENTE,
    )
    s.add(row)
    s.commit()
    return row


def resolve_pending(s: Session, provider: BarProvider, now: datetime) -> int:
    """Résout toutes les décisions arrivées à échéance (trades ET opportunités)."""
    pending = s.scalars(select(PaperDecision).where(PaperDecision.status == EN_ATTENTE)).all()
    due = [d for d in pending if now >= _utc(d.target_time) + BAR + RESOLVE_DELAY]
    if not due:
        return 0
    start = min(_utc(d.bar_time) for d in due)
    closes = provider.get_bars(start, now)["close"]
    changed = 0
    for d in due:
        target = pd.Timestamp(_utc(d.target_time))
        if target in closes.index:
            d.price_exit = float(closes.loc[target])
            gross = d.direction * (d.price_exit / d.price_entry - 1)
            d.pnl_gross = gross * d.size
            d.pnl_net = (gross - (d.cost if d.direction != 0 else 0.0)) * d.size
            d.status = RESOLUE
        elif now >= _utc(d.target_time) + BAR + GIVE_UP_AFTER:
            d.status = NON_COMPTEE
        else:
            continue
        d.resolved_at = _db(now)
        changed += 1
    s.commit()
    return changed


# --------------------------------------------------------------------------- lectures


def decisions_frame(s: Session, session_id: int) -> pd.DataFrame:
    rows = s.scalars(
        select(PaperDecision)
        .where(PaperDecision.session_id == session_id)
        .order_by(PaperDecision.bar_time)
    ).all()
    df = pd.DataFrame([r.to_dict() for r in rows])
    if df.empty:
        return df
    return df.set_index(pd.DatetimeIndex(pd.to_datetime(df["bar_time"], utc=True)))


def trades_with_cumulative(df: pd.DataFrame) -> pd.DataFrame:
    """Trades pris, avec P&L cumulé (brut et net) sur les trades résolus, dans l'ordre."""
    if df.empty:
        return df
    t = df[df["taken"]].copy()
    resolved = t["status"] == RESOLUE
    t["cum_gross"] = t["pnl_gross"].where(resolved, 0.0).cumsum().where(resolved)
    t["cum_net"] = t["pnl_net"].where(resolved, 0.0).cumsum().where(resolved)
    return t


def live_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compteurs en direct (pas de comparaison ni de verdict : ceux-ci sont verrouillés)."""
    if df.empty:
        return {"n_decisions": 0, "n_trades": 0, "n_open": 0, "n_resolved": 0}
    t = df[df["taken"]]
    r = t[t["status"] == RESOLUE]
    return {
        "n_decisions": len(df),
        "n_trades": len(t),
        "n_open": int((t["status"] == EN_ATTENTE).sum()),
        "n_resolved": len(r),
        "n_not_counted": int((t["status"] == NON_COMPTEE).sum()),
        "total_gross_pct": float(r["pnl_gross"].sum() * 100),
        "total_net_pct": float(r["pnl_net"].sum() * 100),
    }


# --------------------------------------------------------------------------- verdict


def opportunities(df: pd.DataFrame) -> pd.DataFrame:
    """Trades non chevauchants de « appliquer la règle à chaque bougie, sans filtre »,
    résolus : le réservoir dans lequel tire l'aléatoire (comme en phase 3)."""
    o = df[(df["direction"] != 0) & (df["status"] == RESOLUE)].sort_index()
    if o.empty:
        return o
    nxt = np.searchsorted(
        o.index.to_numpy(), pd.DatetimeIndex(pd.to_datetime(o["target_time"], utc=True))
    )
    return o.iloc[select_trades(np.ones(len(o), dtype=bool), nxt)]


def random_curves(
    opp_net: np.ndarray, n_trades: int, n_sims: int = N_RANDOM, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """(totaux simulés, courbes cumulées simulées [n_sims × n_opportunités])."""
    rng = np.random.default_rng(seed)
    n = len(opp_net)
    k = min(n_trades, n)
    mask = np.zeros((n_sims, n), dtype=bool)
    for i in range(n_sims):
        mask[i, rng.choice(n, size=k, replace=False)] = True
    curves = np.cumsum(np.where(mask, opp_net[None, :], 0.0), axis=1)
    return curves[:, -1] if n else np.zeros(n_sims), curves


def _q(x: np.ndarray, q: float) -> float:
    return float(np.quantile(x, q)) if len(x) else float("nan")


def verdict(s: Session, now: datetime, n_sims: int = N_RANDOM, seed: int = 0) -> dict[str, Any]:
    """Bilan officiel. Lève VerdictLockedError tant que les 7 jours ne sont pas écoulés."""
    status = session_status(s, now)
    cur = current_session(s)
    if cur is None or status.locked:
        raise VerdictLockedError(status.ends_at)
    df = decisions_frame(s, cur.id)
    out: dict[str, Any] = {
        "session_id": cur.id,
        "started_at": status.started_at,
        "ends_at": status.ends_at,
        "config": status.config,
        "criteria": VERDICT_CRITERIA,
    }
    if df.empty:
        return {**out, "verdict": "insuffisant", "n_trades": 0, "warning": "Aucune décision."}
    t = df[df["taken"] & (df["status"] == RESOLUE)]
    net = t["pnl_net"].to_numpy(dtype=float)
    gross = t["pnl_gross"].to_numpy(dtype=float)
    net_2x = (t["pnl_gross"] - 2 * t["cost"] * t["size"]).to_numpy(dtype=float)
    opp = opportunities(df)
    totals, curves = random_curves(opp["pnl_net"].to_numpy(dtype=float), len(t), n_sims, seed)
    total_net = float(net.sum())
    p1 = total_net > 0
    p2 = bool(len(opp)) and total_net > _q(totals, RANDOM_QUANTILE)
    p3 = float(net_2x.sum()) > 0
    p4 = len(t) >= MIN_TRADES
    verdict_ = "favorable" if (p1 and p2 and p3 and p4) else ("insuffisant" if not p4 else "non")

    def pts(index: pd.Index, values: np.ndarray) -> list[dict[str, Any]]:
        return [
            {"time": ts.to_pydatetime(), "value": float(v) * 100}
            for ts, v in zip(index, values, strict=True)
        ]

    out.update(
        {
            "n_decisions": len(df),
            "n_trades": len(t),
            "n_not_counted": int((df["taken"] & (df["status"] == NON_COMPTEE)).sum()),
            "n_opportunities": len(opp),
            "hit_rate_net": float(np.mean(net > 0)) if len(net) else None,
            "hit_rate_gross": float(np.mean(gross > 0)) if len(gross) else None,
            "total_gross_pct": float(gross.sum() * 100),
            "total_net_pct": total_net * 100,
            "total_net_2x_pct": float(net_2x.sum() * 100),
            "mean_gross_bps": float(gross.mean() * 1e4) if len(gross) else None,
            "mean_net_bps": float(net.mean() * 1e4) if len(net) else None,
            "mean_cost_bps": float((gross - net).mean() * 1e4) if len(net) else None,
            "max_dd_pct": max_drawdown(net) * 100,
            "random_mean_pct": float(totals.mean() * 100) if len(opp) else None,
            "random_q05_pct": _q(totals, 0.05) * 100,
            "random_q95_pct": _q(totals, RANDOM_QUANTILE) * 100,
            "random_percentile": float(np.mean(totals < total_net)) if len(opp) else None,
            "checks": {
                "P1_bat_ne_rien_faire": p1,
                "P2_bat_aleatoire_q95": p2,
                "P3_positif_frais_x2": p3,
                "P4_au_moins_30_trades": p4,
            },
            "verdict": verdict_,
            "curves": {
                "net": pts(t.index, np.cumsum(net)),
                "gross": pts(t.index, np.cumsum(gross)),
                "random_median": pts(opp.index, np.median(curves, axis=0)) if len(opp) else [],
                "random_q05": pts(opp.index, np.quantile(curves, 0.05, axis=0)) if len(opp) else [],
                "random_q95": pts(opp.index, np.quantile(curves, 0.95, axis=0)) if len(opp) else [],
            },
            "warning": (
                "7 jours ≈ 20-40 trades : un résultat positif peut être un coup de chance. "
                "La phase 3 (plusieurs années, hors échantillon) n'a trouvé aucun avantage "
                "après frais pour cette famille de règles. Pas d'argent réel (CLAUDE.md §9)."
            ),
        }
    )
    return out
