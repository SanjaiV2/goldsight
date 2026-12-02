"""Service du trading papier : cycle horaire (décision + résolution) et routes FastAPI.

Il réutilise le modèle, la source de bougies et la base du radar SANS les modifier : il ne
fait que lire P(notable) pour la dernière bougie close et écrire dans ses propres tables.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session, sessionmaker

from goldsight.paper import journal as pj
from goldsight.paper.rules import PaperConfig, Sizing
from goldsight.paper.sizer import VolSizer
from goldsight.radar.live import BarProvider, Clock, take_snapshot, utc_now
from goldsight.radar.model import RadarModel

logger = logging.getLogger(__name__)

PAPER_DISCLAIMER = (
    "Trading papier : positions SIMULÉES, aucun ordre réel, aucun conseil. La phase 3 n'a "
    "trouvé aucun avantage après frais pour ce type de règle ; ce test vérifie en direct."
)


@dataclass
class PaperService:
    model: RadarModel
    provider: BarProvider
    sessions: sessionmaker[Session]
    default_config: PaperConfig
    sizer: VolSizer | None = None
    clock: Clock = utc_now

    def __post_init__(self) -> None:
        pj.create_tables(self.sessions)

    def decide_now(self) -> pj.PaperDecision | None:
        """Applique la règle à la dernière bougie close si une session est en cours."""
        now = self.clock()
        with self.sessions() as s:
            cur = pj.current_session(s)
            if cur is None or not pj.session_status(s, now).running:
                return None
            snap = take_snapshot(self.provider, now)
            if not snap.market_open or snap.features is None:
                return None
            p = float(self.model.predict(snap.features)["p_notable"][0])
            pred_move = None
            if cur.sizing != "fixe":
                if self.sizer is None or self.sizer.version != cur.sizer_version:
                    raise pj.PaperError("Modèle d'ampleur de la session indisponible.")
                pred_move = float(self.sizer.predict_move(snap.features)[0])
            return pj.record_decision(s, cur, snap, p, pred_move)

    def hourly_cycle(self) -> None:
        """Décision (si session en cours) puis résolution ; ne lève jamais."""
        try:
            try:
                self.decide_now()
            except pj.PaperError as exc:
                logger.info("Trading papier : pas de décision (%s)", exc)
            with self.sessions() as s:
                n = pj.resolve_pending(s, self.provider, self.clock())
            logger.info("Trading papier : %d décision(s) résolue(s)", n)
        except Exception:  # ne doit jamais tuer le serveur ni gêner le radar
            logger.exception("Échec du cycle de trading papier")

    def router(self) -> APIRouter:
        return make_router(self)

    def start(self, config: PaperConfig) -> None:
        with self.sessions() as s:
            pj.start_session(
                s,
                self.clock(),
                config,
                self.model.version,
                self.sizer.version if self.sizer else None,
                self.sizer.reference if self.sizer else None,
            )


# --------------------------------------------------------------------------- schémas


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PaperConfigIn(Strict):
    threshold: float | None = None
    lookback: int | None = None
    sizing: Sizing | None = None
    spread_bps: float | None = None
    swap_bps: float | None = None


class PaperSessionOut(Strict):
    running: bool
    started_at: datetime | None
    ends_at: datetime | None
    day: int | None
    days_left: int | None
    locked: bool
    config: dict[str, Any] | None
    default_config: dict[str, Any]
    sizer_available: bool
    summary: dict[str, Any]
    disclaimer: str


class PaperTradeOut(Strict):
    id: int
    bar_time: datetime
    target_time: datetime
    direction: int
    p_notable: float
    trend: float | None
    size: float
    price_entry: float
    price_exit: float | None
    status: str
    cost_bps: float
    pnl_gross_bps: float | None
    pnl_net_bps: float | None
    cum_gross_pct: float | None
    cum_net_pct: float | None


def _bps(x: Any) -> float | None:
    return None if x is None or x != x else float(x) * 1e4


def _pct(x: Any) -> float | None:
    return None if x is None or x != x else float(x) * 100


def make_router(service: PaperService) -> APIRouter:
    router = APIRouter(prefix="/api/paper", tags=["trading papier"])

    def get_db() -> Any:
        with service.sessions() as s:
            yield s

    # NB : alias Annotated local impossible ici (annotations différées) → Depends explicite
    db = Depends(get_db)

    def state(s: Session) -> PaperSessionOut:
        st = pj.session_status(s, service.clock())
        cur = pj.current_session(s)
        df = pj.decisions_frame(s, cur.id) if cur else pd.DataFrame()
        return PaperSessionOut(
            **st.__dict__,
            default_config=service.default_config.as_dict(),
            sizer_available=service.sizer is not None,
            summary=pj.live_summary(df),
            disclaimer=PAPER_DISCLAIMER,
        )

    @router.get("/session", response_model=PaperSessionOut)
    def session_route(s: Session = db) -> PaperSessionOut:
        return state(s)

    @router.post("/start", response_model=PaperSessionOut)
    def start_route(s: Session = db, body: PaperConfigIn | None = None) -> PaperSessionOut:
        overrides = {k: v for k, v in (body.model_dump() if body else {}).items() if v is not None}
        try:
            cfg = PaperConfig(**{**service.default_config.as_dict(), **overrides})
            service.start(cfg)
        except (pj.PaperError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc
        service.hourly_cycle()  # décision immédiate sur la dernière bougie close
        return state(s)

    @router.get("/trades", response_model=list[PaperTradeOut])
    def trades_route(
        s: Session = db, limit: int = Query(500, ge=1, le=5000)
    ) -> list[PaperTradeOut]:
        cur = pj.current_session(s)
        if cur is None:
            return []
        t = pj.trades_with_cumulative(pj.decisions_frame(s, cur.id))
        if t.empty:
            return []
        out = [
            PaperTradeOut(
                id=int(r["id"]),
                bar_time=r["bar_time"],
                target_time=r["target_time"],
                direction=int(r["direction"]),
                p_notable=float(r["p_notable"]),
                trend=None if r["trend"] is None or r["trend"] != r["trend"] else r["trend"],
                size=float(r["size"]),
                price_entry=float(r["price_entry"]),
                price_exit=None if r["price_exit"] != r["price_exit"] else r["price_exit"],
                status=r["status"],
                cost_bps=float(r["cost"]) * 1e4,
                pnl_gross_bps=_bps(r["pnl_gross"]),
                pnl_net_bps=_bps(r["pnl_net"]),
                cum_gross_pct=_pct(r["cum_gross"]),
                cum_net_pct=_pct(r["cum_net"]),
            )
            for _, r in t.iterrows()
        ]
        return out[::-1][:limit]  # plus récent d'abord

    @router.get("/verdict")
    def verdict_route(s: Session = db) -> dict[str, Any]:
        try:
            return pj.verdict(s, service.clock())
        except pj.VerdictLockedError as exc:
            raise HTTPException(
                423,
                {"message": str(exc), "ends_at": exc.ends_at.isoformat() if exc.ends_at else None},
            ) from exc

    return router
