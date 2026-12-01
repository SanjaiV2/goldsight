"""Constantes et chemins partagés par tout le projet."""

from __future__ import annotations

import os
from pathlib import Path

# Racine du dépôt (src/goldsight/config.py -> ../../)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Dossiers de données. `raw` ne doit JAMAIS être modifié après téléchargement.
DATA_DIR: Path = Path(os.environ.get("GOLDSIGHT_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR: Path = DATA_DIR / "raw"
INTERIM_DIR: Path = DATA_DIR / "interim"
PROCESSED_DIR: Path = DATA_DIR / "processed"

# Schéma standard d'un DataFrame de bougies dans tout le projet :
# index `timestamp` (datetime64[ns, UTC], ouverture de la bougie), colonnes OHLCV float64.
OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
INDEX_NAME: str = "timestamp"

# URL de la base PostgreSQL (journal des prédictions). Surchargée par la variable d'env.
DATABASE_URL: str = os.environ.get(
    "DATABASE_URL",
    "postgresql+psycopg://goldsight:goldsight@localhost:5433/goldsight",
)
