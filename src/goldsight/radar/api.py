"""API FastAPI du radar de volatilité + tâche horaire (APScheduler) + interface web.

    uv run goldsight-radar            # http://127.0.0.1:8000

Variables d'environnement : DATABASE_URL, RADAR_MODEL_PATH, RADAR_AUTO_PREDICT (1/0),
RADAR_SCHEDULER (1/0), FRONTEND_DIST (dossier du build React).

Le radar prédit une AMPLEUR, jamais une direction, et ne donne aucun conseil.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session, sessionmaker

from goldsight.config import DATABASE_URL, PROJECT_ROOT
from goldsight.radar.journal import (
    BilanLockedError,
    JournalError,
    bilan,
    list_predictions,
    live_calibration,
    make_session_factory,
    record_prediction,
    resolve_pending,
    start_week_test,
    week_test_status,
)
from goldsight.radar.live import BarProvider, Clock, DukascopyProvider, take_snapshot, utc_now
from goldsight.radar.model import MODEL_PATH, RadarModel, load_model

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "Prévision de volatilité, pas de direction. Aucun conseil d'achat ou de vente. "
    "Analyse statistique expérimentale."
)
NOTABLE_DECISION = 0.5


# --------------------------------------------------------------------------- schémas


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RadarOut(Strict):
    market_open: bool
    bar_time: datetime | None
    target_time: datetime | None
    price: float | None
    p_notable: float | None
    p_persistence: float | None
    label: str | None  # "notable" | "calme"
    threshold_pct: float
    model_version: str
    journal_id: int | None
    disclaimer: str


class Candle(Strict):
    time: int
    open: float
    high: float
    low: float
    close: float


class JournalRow(Strict):
    id: int
    created_at: datetime
    bar_time: datetime
    target_time: datetime
    price_entry: float
    p_notable: float
    p_persistence: float
    threshold: float
    model_version: str
    source: str
    status: str
    price_exit: float | None
    move_abs: float | None
    realized_notable: bool | None
    resolved_at: datetime | None


class TestOut(Strict):
    running: bool
    started_at: datetime | None
    ends_at: datetime | None
    day: int | None
    days_left: int | None
    locked: bool


class CalibrationBin(Strict):
    bin_low: float
    bin_high: float
    n: int
    p_mean: float | None
    observed: float | None


class CalibrationOut(Strict):
    n: int
    bins: list[CalibrationBin]
    warning: str


# --------------------------------------------------------------------------- services


@dataclass
class RadarService:
    model: RadarModel
    provider: BarProvider
    sessions: sessionmaker[Session]
    clock: Clock = utc_now

    def predict_now(self, source: str) -> RadarOut:
        snap = take_snapshot(self.provider, self.clock())
        base = {
            "threshold_pct": self.model.threshold * 100,
            "model_version": self.model.version,
            "disclaimer": DISCLAIMER,
            "bar_time": snap.bar_time,
            "target_time": snap.target_time,
            "price": snap.price,
        }
        if not snap.market_open or snap.features is None:
            return RadarOut(
                market_open=False,
                p_notable=None,
                p_persistence=None,
                label=None,
                journal_id=None,
                **base,
            )
        probs = {k: float(v[0]) for k, v in self.model.predict(snap.features).items()}
        journal_id = None
        with self.sessions() as s:
            try:
                row = record_prediction(
                    s, snap, probs, self.model.threshold, self.model.version, source
                )
                journal_id = row.id
            except JournalError as exc:
                logger.warning("Prédiction non journalisée : %s", exc)
        return RadarOut(
            market_open=True,
            p_notable=probs["p_notable"],
            p_persistence=probs["p_persistence"],
            label="notable" if probs["p_notable"] > NOTABLE_DECISION else "calme",
            journal_id=journal_id,
            **base,
        )

    def hourly_cycle(self, auto_predict: bool) -> None:
        """Tâche horaire : prédiction automatique (si activée) puis résolution."""
        try:
            if auto_predict:
                self.predict_now("auto")
            with self.sessions() as s:
                n = resolve_pending(s, self.provider, self.clock())
            logger.info("Cycle horaire : %d prédiction(s) résolue(s)", n)
        except Exception:  # la tâche ne doit jamais tuer le serveur
            logger.exception("Échec du cycle horaire")


def get_db(request: Request) -> Iterator[Session]:
    """Session de base de données par requête (dépendance FastAPI)."""
    with request.app.state.service.sessions() as s:
        yield s


DB = Annotated[Session, Depends(get_db)]


def _flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip() not in {"0", "false", "False", ""}


def _default_paper(service: RadarService) -> Any:
    """Module de trading papier (goldsight.paper), branché à côté du radar sans le modifier.
    Désactivable avec PAPER_TRADING=0."""
    if not _flag("PAPER_TRADING"):
        return None
    from goldsight.paper.rules import PaperConfig
    from goldsight.paper.service import PaperService
    from goldsight.paper.sizer import load_sizer, sizer_path

    model_path = Path(os.environ.get("RADAR_MODEL_PATH", MODEL_PATH))
    return PaperService(
        model=service.model,
        provider=service.provider,
        sessions=service.sessions,
        default_config=PaperConfig.from_env(),
        sizer=load_sizer(sizer_path(model_path)),
        clock=service.clock,
    )


def create_app(
    service: RadarService | None = None,
    start_scheduler: bool | None = None,
    frontend_dist: Path | None = None,
    paper: Any = "auto",
) -> FastAPI:
    if service is None:
        service = RadarService(
            model=load_model(Path(os.environ.get("RADAR_MODEL_PATH", MODEL_PATH))),
            provider=DukascopyProvider(),
            sessions=make_session_factory(DATABASE_URL),
        )
    if paper == "auto":
        try:
            paper = _default_paper(service)
        except Exception:  # le trading papier ne doit jamais empêcher le radar de démarrer
            logger.exception("Trading papier désactivé (échec d'initialisation)")
            paper = None
    run_scheduler = _flag("RADAR_SCHEDULER") if start_scheduler is None else start_scheduler
    auto = _flag("RADAR_AUTO_PREDICT")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Iterator[None]:  # type: ignore[misc]
        scheduler = None
        if run_scheduler:
            scheduler = BackgroundScheduler(timezone="UTC")
            scheduler.add_job(
                service.hourly_cycle,
                CronTrigger(minute=3),
                args=[auto],
                id="cycle_horaire",
                max_instances=1,
                coalesce=True,
            )
            if paper is not None:
                # une minute après le radar : même source (cache), tables séparées
                scheduler.add_job(
                    paper.hourly_cycle,
                    CronTrigger(minute=4),
                    id="cycle_trading_papier",
                    max_instances=1,
                    coalesce=True,
                )
            scheduler.start()
            service.hourly_cycle(auto)
            if paper is not None:
                paper.hourly_cycle()  # rattrapage au démarrage, comme le radar
        yield
        if scheduler is not None:
            scheduler.shutdown(wait=False)

    app = FastAPI(title="GOLDSIGHT — radar de volatilité", lifespan=lifespan)

    app.state.service = service

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model_version": service.model.version}

    @app.get("/api/radar", response_model=RadarOut)
    def radar() -> RadarOut:
        try:
            return service.predict_now("affichage")
        except Exception as exc:  # source indisponible, etc.
            logger.exception("Radar indisponible")
            raise HTTPException(503, f"Données indisponibles : {exc}") from exc

    @app.get("/api/bars", response_model=list[Candle])
    def bars(hours: int = Query(120, ge=24, le=24 * 30)) -> list[Candle]:
        snap = take_snapshot(service.provider, service.clock())
        df = snap.bars.tail(hours)
        return [
            Candle(time=int(t.timestamp()), open=r.open, high=r.high, low=r.low, close=r.close)
            for t, r in zip(df.index, df.itertuples(), strict=True)
        ]

    @app.get("/api/journal", response_model=list[JournalRow])
    def journal(s: DB, limit: int = Query(200, ge=1, le=2000)) -> list[JournalRow]:
        return [JournalRow(**r.to_dict()) for r in list_predictions(s, limit)]

    @app.get("/api/test", response_model=TestOut)
    def test_state(s: DB) -> TestOut:
        return TestOut(**week_test_status(s, service.clock()).__dict__)

    @app.post("/api/test/start", response_model=TestOut)
    def test_start(s: DB) -> TestOut:
        try:
            start_week_test(s, service.clock())
        except JournalError as exc:
            raise HTTPException(409, str(exc)) from exc
        return TestOut(**week_test_status(s, service.clock()).__dict__)

    @app.get("/api/calibration", response_model=CalibrationOut)
    def calibration(s: DB) -> CalibrationOut:
        c = live_calibration(s)
        return CalibrationOut(
            n=c["n"],
            bins=[CalibrationBin(**b) for b in c["bins"]],
            warning="Courbe en direct : tant que n est faible, ne rien conclure.",
        )

    @app.get("/api/bilan")
    def bilan_route(s: DB) -> dict[str, Any]:
        try:
            return bilan(s, service.clock())
        except BilanLockedError as exc:
            raise HTTPException(
                423,
                {"message": str(exc), "ends_at": exc.ends_at.isoformat() if exc.ends_at else None},
            ) from exc

    if paper is not None:
        app.include_router(paper.router())

    dist = frontend_dist or Path(
        os.environ.get("FRONTEND_DIST", PROJECT_ROOT / "frontend" / "dist")
    )
    if (dist / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            return FileResponse(dist / "index.html")

    return app


def main() -> int:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run(
        create_app(),
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
