"""Journal des prédictions (PostgreSQL via SQLAlchemy), résolution automatique, test 7 jours.

Chaque prédiction affichée (ou faite par la tâche horaire) devient UNE ligne par bougie :
- `en_attente` jusqu'à la clôture de la bougie T+4 h ;
- `resolue` : on lit le vrai close de la bougie T+4 h (horodatage exact) → `move_abs`,
  `realise_notable` (ampleur > seuil) ;
- `non_comptee` : la bougie T+4 h n'existe pas (pause quotidienne, week-end, férié) — même
  règle qu'à l'entraînement, où ces échantillons étaient abandonnés.

Garde-fous : pas de prédiction rétroactive (une ligne ne peut concerner qu'une bougie close
depuis moins de `MAX_PREDICTION_AGE`), ni antérieure à `LIVE_START` (fin des données
téléchargées, donc fin du coffre-fort) : le journal ne contient que du jamais-vu.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Boolean, DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from goldsight.radar.live import BAR, BarProvider, Snapshot

LIVE_START = datetime(2026, 12, 1, tzinfo=UTC)  # données postérieures au coffre-fort
MAX_PREDICTION_AGE = timedelta(hours=3)
RESOLVE_DELAY = timedelta(minutes=2)  # marge après la clôture de la bougie cible
GIVE_UP_AFTER = timedelta(hours=6)  # bougie cible toujours absente → non comptée
TEST_DURATION = timedelta(days=7)

EN_ATTENTE, RESOLUE, NON_COMPTEE = "en_attente", "resolue", "non_comptee"


def _db(dt: datetime | pd.Timestamp) -> datetime:
    """Stockage en UTC « naïf » (portable PostgreSQL / SQLite)."""
    ts = pd.Timestamp(dt)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.tz_localize(None).to_pydatetime()


def _utc(dt: datetime | None) -> datetime | None:
    return None if dt is None else dt.replace(tzinfo=UTC)


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    bar_time: Mapped[datetime] = mapped_column(DateTime, unique=True, index=True)
    target_time: Mapped[datetime] = mapped_column(DateTime, index=True)
    price_entry: Mapped[float] = mapped_column(Float)
    p_notable: Mapped[float] = mapped_column(Float)
    p_persistence: Mapped[float] = mapped_column(Float)
    p_persistence_hour: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(64))
    source: Mapped[str] = mapped_column(String(16))  # affichage | auto
    status: Mapped[str] = mapped_column(String(16), default=EN_ATTENTE, index=True)
    price_exit: Mapped[float | None] = mapped_column(Float, nullable=True)
    move_abs: Mapped[float | None] = mapped_column(Float, nullable=True)
    realized_notable: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": _utc(self.created_at),
            "bar_time": _utc(self.bar_time),
            "target_time": _utc(self.target_time),
            "price_entry": self.price_entry,
            "p_notable": self.p_notable,
            "p_persistence": self.p_persistence,
            "threshold": self.threshold,
            "model_version": self.model_version,
            "source": self.source,
            "status": self.status,
            "price_exit": self.price_exit,
            "move_abs": self.move_abs,
            "realized_notable": self.realized_notable,
            "resolved_at": _utc(self.resolved_at),
        }


class WeekTest(Base):
    __tablename__ = "test_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime)
    ends_at: Mapped[datetime] = mapped_column(DateTime)


def make_session_factory(url: str) -> sessionmaker[Session]:
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs = {"connect_args": {"check_same_thread": False}, "poolclass": StaticPool}
    engine: Engine = create_engine(url, **kwargs)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


# --------------------------------------------------------------------------- prédictions


class JournalError(ValueError):
    pass


def record_prediction(
    session: Session,
    snapshot: Snapshot,
    probs: dict[str, float],
    threshold: float,
    model_version: str,
    source: str,
) -> Prediction:
    """Enregistre la prédiction de la dernière bougie close (une seule ligne par bougie)."""
    if snapshot.bar_time is None or snapshot.price is None or not snapshot.market_open:
        raise JournalError("Marché fermé : aucune prédiction à enregistrer.")
    bar_close = snapshot.bar_time.to_pydatetime() + BAR
    if snapshot.now - bar_close > MAX_PREDICTION_AGE:
        raise JournalError("Prédiction rétroactive refusée.")
    if snapshot.bar_time.to_pydatetime() < LIVE_START:
        raise JournalError("Bougie antérieure au direct (période du coffre-fort) refusée.")
    existing = session.scalar(
        select(Prediction).where(Prediction.bar_time == _db(snapshot.bar_time))
    )
    if existing is not None:
        return existing
    row = Prediction(
        created_at=_db(snapshot.now),
        bar_time=_db(snapshot.bar_time),
        target_time=_db(snapshot.bar_time + pd.Timedelta(hours=4)),
        price_entry=snapshot.price,
        p_notable=float(probs["p_notable"]),
        p_persistence=float(probs["p_persistence"]),
        p_persistence_hour=float(probs["p_persistence_hour"]),
        threshold=threshold,
        model_version=model_version,
        source=source,
        status=EN_ATTENTE,
    )
    session.add(row)
    session.commit()
    return row


def resolve_pending(session: Session, provider: BarProvider, now: datetime) -> int:
    """Résout les prédictions arrivées à échéance. Renvoie le nombre de lignes modifiées."""
    pending = session.scalars(select(Prediction).where(Prediction.status == EN_ATTENTE)).all()
    due = [p for p in pending if now >= _utc(p.target_time) + BAR + RESOLVE_DELAY]
    if not due:
        return 0
    start = min(_utc(p.bar_time) for p in due)
    bars = provider.get_bars(start, now)
    closes = bars["close"]
    changed = 0
    for p in due:
        target = pd.Timestamp(_utc(p.target_time))
        if target in closes.index:
            p.price_exit = float(closes.loc[target])
            p.move_abs = abs(p.price_exit / p.price_entry - 1)
            p.realized_notable = bool(p.move_abs > p.threshold)
            p.status = RESOLUE
        elif now >= _utc(p.target_time) + BAR + GIVE_UP_AFTER:
            p.status = NON_COMPTEE
        else:
            continue
        p.resolved_at = _db(now)
        changed += 1
    session.commit()
    return changed


def list_predictions(session: Session, limit: int = 500) -> list[Prediction]:
    stmt = select(Prediction).order_by(Prediction.bar_time.desc()).limit(limit)
    return list(session.scalars(stmt).all())


# --------------------------------------------------------------------------- test 7 jours


@dataclass(frozen=True)
class WeekTestStatus:
    running: bool
    started_at: datetime | None
    ends_at: datetime | None
    day: int | None  # J+1 … J+7
    days_left: int | None
    locked: bool


def current_week_test(session: Session) -> WeekTest | None:
    return session.scalar(select(WeekTest).order_by(WeekTest.started_at.desc()).limit(1))


def start_week_test(session: Session, now: datetime) -> WeekTest:
    cur = current_week_test(session)
    if cur is not None and now < _utc(cur.ends_at):
        raise JournalError("Un test est déjà en cours.")
    test = WeekTest(started_at=_db(now), ends_at=_db(now + TEST_DURATION))
    session.add(test)
    session.commit()
    return test


def week_test_status(session: Session, now: datetime) -> WeekTestStatus:
    cur = current_week_test(session)
    if cur is None:
        return WeekTestStatus(False, None, None, None, None, True)
    start, end = _utc(cur.started_at), _utc(cur.ends_at)
    assert start is not None and end is not None
    running = now < end
    elapsed = now - start
    day = min(int(elapsed / timedelta(days=1)) + 1, 7)
    left = max(int(np.ceil((end - now) / timedelta(days=1))), 0)
    return WeekTestStatus(running, start, end, day, left, running)


# --------------------------------------------------------------------------- bilan et calibration

CALIBRATION_BINS = np.linspace(0, 1, 6)  # 5 classes de 20 points : n faible en direct


def calibration_bins(p: np.ndarray, y: np.ndarray) -> list[dict[str, float]]:
    out = []
    for lo, hi in itertools.pairwise(CALIBRATION_BINS):
        mask = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        n = int(mask.sum())
        out.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "n": n,
                "p_mean": float(p[mask].mean()) if n else None,
                "observed": float(y[mask].mean()) if n else None,
            }
        )
    return out


def _resolved(
    session: Session, start: datetime | None = None, end: datetime | None = None
) -> pd.DataFrame:
    stmt = select(Prediction).where(Prediction.status == RESOLUE)
    # fenêtre du test = moment où la prédiction a été FAITE (created_at)
    if start is not None:
        stmt = stmt.where(Prediction.created_at >= _db(start))
    if end is not None:
        stmt = stmt.where(Prediction.created_at < _db(end))
    rows = [r.to_dict() for r in session.scalars(stmt).all()]
    return pd.DataFrame(rows)


def live_calibration(session: Session) -> dict[str, Any]:
    df = _resolved(session)
    if df.empty:
        return {"n": 0, "bins": calibration_bins(np.array([]), np.array([]))}
    p, y = df["p_notable"].to_numpy(), df["realized_notable"].astype(float).to_numpy()
    return {"n": len(df), "bins": calibration_bins(p, y)}


class BilanLockedError(PermissionError):
    def __init__(self, ends_at: datetime | None) -> None:
        super().__init__("Bilan verrouillé jusqu'à la fin du test de 7 jours.")
        self.ends_at = ends_at


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def bilan(session: Session, now: datetime) -> dict[str, Any]:
    """Bilan officiel du test 7 jours. Lève BilanLockedError tant que le test n'est pas fini."""
    status = week_test_status(session, now)
    if status.started_at is None or status.locked:
        raise BilanLockedError(status.ends_at)
    df = _resolved(session, status.started_at, status.ends_at)
    all_rows = session.scalars(
        select(Prediction).where(
            Prediction.created_at >= _db(status.started_at),
            Prediction.created_at < _db(status.ends_at),
        )
    ).all()
    out: dict[str, Any] = {
        "started_at": status.started_at,
        "ends_at": status.ends_at,
        "n_predictions": len(all_rows),
        "n_resolved": len(df),
        "n_not_counted": sum(r.status == NON_COMPTEE for r in all_rows),
    }
    if df.empty:
        return {**out, "warning": "Aucune prédiction résolue pendant le test."}
    p = df["p_notable"].to_numpy()
    y = df["realized_notable"].astype(float).to_numpy()
    base = float(y.mean())
    out.update(
        {
            "notable_rate": base,
            "mean_p": float(p.mean()),
            "accuracy": float(np.mean((p > 0.5) == (y == 1))),
            "brier_model": _brier(p, y),
            "brier_persistence": _brier(df["p_persistence"].to_numpy(), y),
            "brier_constant_50": _brier(np.full_like(p, 0.5), y),
            "calibration": calibration_bins(p, y),
            "moves_quartiles_pct": {
                k: float(v) * 100 for k, v in df["move_abs"].quantile([0.25, 0.5, 0.75]).items()
            },
            "warning": (
                "Une semaine ≈ 100 prédictions horaires dont les fenêtres de 4 h se chevauchent "
                "(≈ 25-30 observations indépendantes) : premier aperçu, pas une preuve. "
                "Le juge de paix reste la validation sur plusieurs années."
            ),
        }
    )
    out["model_beats_persistence"] = out["brier_model"] < out["brier_persistence"]
    return out
