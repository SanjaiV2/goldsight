"""Test de connexion PostgreSQL (ignoré si aucune base n'est joignable)."""

from __future__ import annotations

import pytest
from sqlalchemy.exc import OperationalError

from goldsight.db import check_connection


def test_connexion_postgres() -> None:
    try:
        version = check_connection()
    except OperationalError:
        pytest.skip("PostgreSQL non joignable (lancer : docker compose up -d db)")
    assert "PostgreSQL" in version
