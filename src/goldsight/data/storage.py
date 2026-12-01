"""Sauvegarde des données brutes en Parquet.

Règle du projet : les fichiers de `data/raw/` sont **immuables**. On ne réécrit jamais
un fichier brut existant ; tout traitement produit une copie dans `interim/` ou `processed/`.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from goldsight.config import RAW_DIR

_META_KEY = b"goldsight"


def raw_filename(source: str, start: datetime, end: datetime) -> str:
    return f"{source}_xauusd_h1_{start:%Y%m%d}_{end:%Y%m%d}.parquet"


def save_raw(
    df: pd.DataFrame,
    source: str,
    start: datetime,
    end: datetime,
    raw_dir: Path = RAW_DIR,
    **extra_meta: str,
) -> Path:
    """Écrit les données brutes + métadonnées de provenance. Refuse d'écraser un fichier."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / raw_filename(source, start, end)
    if path.exists():
        raise FileExistsError(f"{path} existe déjà : les données brutes ne sont jamais écrasées.")

    meta = {
        "source": source,
        "requested_start": start.isoformat(),
        "requested_end": end.isoformat(),
        "downloaded_at": datetime.now(UTC).isoformat(),
        "timezone": "UTC",
        "bar_timestamp": "open",
        **extra_meta,
    }
    table = pa.Table.from_pandas(df, preserve_index=True)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), _META_KEY: json.dumps(meta).encode()}
    )
    pq.write_table(table, path)
    return path


def load_raw(path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Relit un fichier brut et ses métadonnées de provenance."""
    table = pq.read_table(path)
    meta = json.loads((table.schema.metadata or {}).get(_META_KEY, b"{}"))
    return table.to_pandas(), meta
