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
# Coffre-fort (holdout) : dossier séparé, ouvert UNE SEULE FOIS pour le test final.
HOLDOUT_DIR: Path = DATA_DIR / "holdout"

# ------------------------------------------------------------------ cible (label)
# Horizon : close de la bougie T+4 h comparé au close de la bougie T.
HORIZON_HOURS: int = 4
# Seuil de la zone neutre, en rendement relatif. PROVISOIRE : ~2 × spread typique du gold
# (~0,02 %). Il sera fixé en phase 3 à partir du spread réellement mesuré.
NEUTRAL_THRESHOLD: float = 0.0004

# ------------------------------------------------------------------ découpage
# Début du coffre-fort : tout ce qui commence à cette date ou après est INTERDIT avant le
# test final (≈ 17 derniers mois des données téléchargées, qui se terminent fin nov. 2026).
HOLDOUT_START: str = "2025-07-01"
# Découpage chronologique simple de la période de développement (avant le coffre-fort).
DEV_TEST_START: str = "2023-01-01"

# Schéma standard d'un DataFrame de bougies dans tout le projet :
# index `timestamp` (datetime64[ns, UTC], ouverture de la bougie), colonnes OHLCV float64.
OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
INDEX_NAME: str = "timestamp"

# URL de la base PostgreSQL (journal des prédictions). Surchargée par la variable d'env.
DATABASE_URL: str = os.environ.get(
    "DATABASE_URL",
    "postgresql+psycopg://goldsight:goldsight@localhost:5433/goldsight",
)
