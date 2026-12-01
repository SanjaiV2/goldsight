"""Connexion PostgreSQL (le journal des prédictions y vivra à partir de la phase 5)."""

from __future__ import annotations

from sqlalchemy import Engine, create_engine, text

from goldsight.config import DATABASE_URL


def get_engine(url: str = DATABASE_URL) -> Engine:
    return create_engine(url, pool_pre_ping=True)


def check_connection(url: str = DATABASE_URL) -> str:
    """Renvoie la version du serveur PostgreSQL ; lève une exception si injoignable."""
    with get_engine(url).connect() as conn:
        return str(conn.execute(text("SELECT version()")).scalar_one())


if __name__ == "__main__":
    print(check_connection())
