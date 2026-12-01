"""Pipeline phase 1 : brut → nettoyage → features → labels → dev / coffre-fort → Parquet.

    uv run goldsight-build                      # utilise le fichier brut Dukascopy le plus long
    uv run goldsight-build --threshold 0.0005   # autre seuil de zone neutre

Sorties :
- `data/processed/dataset_dev.parquet` : période de développement (2016 → juin 2025),
  seule autorisée pour entraîner, valider, choisir des réglages ;
- `data/holdout/dataset_holdout.parquet` : **coffre-fort**, en lecture seule, chargeable
  uniquement via `load_holdout()` avec déverrouillage explicite (voir ci-dessous).

LE COFFRE-FORT
--------------
Les ~17 derniers mois (depuis `HOLDOUT_START`) ne servent qu'UNE fois, pour le test final,
quand le modèle et tous ses réglages sont figés. Si on le regarde avant, même « juste pour
voir », chaque décision prise ensuite est contaminée et le test final n'est plus honnête.
Garde-fous :
1. fichier séparé, dans un dossier séparé, en lecture seule ;
2. `load_dataset()` ne renvoie jamais le coffre-fort et vérifie qu'il n'y a aucune fuite ;
3. `load_holdout()` exige la variable d'environnement `GOLDSIGHT_UNLOCK_HOLDOUT` égale à
   `HOLDOUT_UNLOCK_PHRASE` ET une raison écrite ; chaque ouverture est consignée dans
   `data/holdout/ACCESS_LOG.txt` (date, utilisateur, commit, raison) ;
4. le rapport de construction n'affiche que la taille et les dates du coffre-fort, jamais
   la répartition de ses labels.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import stat
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from goldsight.config import (
    DEV_TEST_START,
    HOLDOUT_DIR,
    HOLDOUT_START,
    HORIZON_HOURS,
    NEUTRAL_THRESHOLD,
    PROCESSED_DIR,
    RAW_DIR,
)
from goldsight.data.cleaning import clean_bars
from goldsight.data.storage import load_raw
from goldsight.features.indicators import FEATURE_COLUMNS, build_features
from goldsight.features.labels import make_labels
from goldsight.split import assert_no_holdout, split_dev_holdout, split_train_test

DEV_FILENAME = "dataset_dev.parquet"
HOLDOUT_FILENAME = "dataset_holdout.parquet"
ACCESS_LOG = "ACCESS_LOG.txt"
HOLDOUT_UNLOCK_ENV = "GOLDSIGHT_UNLOCK_HOLDOUT"
HOLDOUT_UNLOCK_PHRASE = "TEST-FINAL-MODELE-FIGE"
_META_KEY = b"goldsight"

# Le coffre-fort doit couvrir entre 12 et 18 mois de données.
HOLDOUT_MIN_MONTHS, HOLDOUT_MAX_MONTHS = 12, 18


class HoldoutLockedError(PermissionError):
    """Tentative d'ouverture du coffre-fort sans déverrouillage explicite."""


# --------------------------------------------------------------------------- construction


def build_samples(
    bars: pd.DataFrame,
    horizon_hours: int = HORIZON_HOURS,
    threshold: float = NEUTRAL_THRESHOLD,
) -> pd.DataFrame:
    """Bougies propres → une ligne par échantillon complet (features + label).

    Les features sont calculées sur toute la série (elles sont causales, donc les lignes du
    coffre-fort n'influencent pas celles d'avant) puis jointes aux labels. On abandonne :
    les lignes de préchauffage (features incomplètes) et celles sans bougie T+4 h.
    """
    features = build_features(bars)
    labels = make_labels(bars, horizon_hours=horizon_hours, threshold=threshold)
    samples = features.join(labels, how="inner")
    return samples.dropna(subset=list(FEATURE_COLUMNS))


def holdout_span_months(data_end: pd.Timestamp, holdout_start: str | pd.Timestamp) -> float:
    start = (
        pd.Timestamp(holdout_start, tz="UTC") if isinstance(holdout_start, str) else holdout_start
    )
    return (data_end - start).days / 30.44


def validate_holdout_span(data_end: pd.Timestamp, holdout_start: str | pd.Timestamp) -> None:
    months = holdout_span_months(data_end, holdout_start)
    if not HOLDOUT_MIN_MONTHS <= months <= HOLDOUT_MAX_MONTHS:
        raise ValueError(
            f"Le coffre-fort couvre {months:.1f} mois ; attendu entre "
            f"{HOLDOUT_MIN_MONTHS} et {HOLDOUT_MAX_MONTHS}. Ajuster HOLDOUT_START."
        )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def _write_parquet(df: pd.DataFrame, path: Path, meta: dict[str, object]) -> None:
    table = pa.Table.from_pandas(df, preserve_index=True)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), _META_KEY: json.dumps(meta).encode()}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():  # le coffre-fort est en lecture seule : on rend l'écriture possible
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
    pq.write_table(table, path)


def _read_parquet(path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    table = pq.read_table(path)
    meta = json.loads((table.schema.metadata or {}).get(_META_KEY, b"{}"))
    return table.to_pandas(), meta


def save_datasets(
    dev: pd.DataFrame,
    holdout: pd.DataFrame,
    meta: dict[str, object],
    processed_dir: Path = PROCESSED_DIR,
    holdout_dir: Path = HOLDOUT_DIR,
) -> tuple[Path, Path]:
    assert_no_holdout(dev, meta["holdout_start"])  # type: ignore[arg-type]
    dev_path = processed_dir / DEV_FILENAME
    holdout_path = holdout_dir / HOLDOUT_FILENAME
    _write_parquet(dev, dev_path, {**meta, "part": "dev"})
    _write_parquet(holdout, holdout_path, {**meta, "part": "holdout"})
    holdout_path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # lecture seule
    return dev_path, holdout_path


# --------------------------------------------------------------------------- chargement


def load_dataset(processed_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, dict[str, object]]:
    """Charge la période de développement (seule autorisée en phases 2-4)."""
    df, meta = _read_parquet(processed_dir / DEV_FILENAME)
    assert_no_holdout(df, str(meta.get("holdout_start", HOLDOUT_START)))
    return df, meta


def load_holdout(
    reason: str, holdout_dir: Path = HOLDOUT_DIR
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Ouvre le coffre-fort. RÉSERVÉ AU TEST FINAL, modèle et réglages figés.

    Exige `GOLDSIGHT_UNLOCK_HOLDOUT=TEST-FINAL-MODELE-FIGE` et une raison écrite.
    Chaque ouverture est consignée dans ACCESS_LOG.txt (à commiter avec le rapport final).
    """
    if os.environ.get(HOLDOUT_UNLOCK_ENV) != HOLDOUT_UNLOCK_PHRASE:
        raise HoldoutLockedError(
            "Coffre-fort verrouillé. Il ne s'ouvre qu'une fois, pour le test final, quand "
            "le modèle est figé. Voir la docstring de goldsight.dataset."
        )
    if len(reason.strip()) < 10:
        raise HoldoutLockedError("Indiquer une raison explicite (au moins 10 caractères).")

    holdout_dir.mkdir(parents=True, exist_ok=True)
    with (holdout_dir / ACCESS_LOG).open("a", encoding="utf-8") as log:
        log.write(
            f"{datetime.now(UTC).isoformat()} | {getpass.getuser()} | commit {_git_commit()} "
            f"| {reason.strip()}\n"
        )
    return _read_parquet(holdout_dir / HOLDOUT_FILENAME)


# --------------------------------------------------------------------------- CLI


def _distribution(df: pd.DataFrame) -> str:
    pct = df["label"].value_counts(normalize=True).reindex(["hausse", "baisse", "neutre"])
    return ", ".join(f"{k} {v:.1%}" for k, v in pct.items())


def _default_raw() -> Path:
    files = sorted(RAW_DIR.glob("dukascopy_xauusd_h1_*.parquet"), key=lambda p: p.stat().st_size)
    if not files:
        raise FileNotFoundError("Aucun brut Dukascopy : lancer d'abord goldsight-fetch.")
    return files[-1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Construit le jeu de données de la phase 1.")
    parser.add_argument("--raw", type=Path, default=None, help="fichier brut Parquet")
    parser.add_argument("--threshold", type=float, default=NEUTRAL_THRESHOLD)
    parser.add_argument("--horizon", type=int, default=HORIZON_HOURS)
    args = parser.parse_args(argv)

    raw_path = args.raw or _default_raw()
    raw, raw_meta = load_raw(raw_path)
    bars, cleaning = clean_bars(raw)
    samples = build_samples(bars, horizon_hours=args.horizon, threshold=args.threshold)

    data_end = bars.index.max()
    validate_holdout_span(data_end, HOLDOUT_START)
    dev, holdout = split_dev_holdout(samples)
    train, test = split_train_test(dev)

    n_no_target = len(bars) - len(make_labels(bars, args.horizon, args.threshold))
    meta: dict[str, object] = {
        "created_at": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(),
        "raw_file": raw_path.name,
        "raw_sha256": _sha256(raw_path),
        "raw_source": raw_meta.get("source", "?"),
        "horizon_hours": args.horizon,
        "neutral_threshold": args.threshold,
        "threshold_status": "provisoire (fixé en phase 3)",
        "holdout_start": HOLDOUT_START,
        "dev_test_start": DEV_TEST_START,
        "feature_columns": list(FEATURE_COLUMNS),
    }
    dev_path, holdout_path = save_datasets(dev, holdout, meta)

    print(cleaning.summary())
    print(f"Bougies propres            : {len(bars)}")
    print(f"Sans bougie T+{args.horizon} h (abandon) : {n_no_target}")
    print(f"Préchauffage / NaN (abandon): {len(bars) - n_no_target - len(samples)}")
    print(f"Échantillons complets      : {len(samples)}  ({len(FEATURE_COLUMNS)} features)")
    print(f"Seuil neutre (provisoire)  : {args.threshold:.4%}")
    print(f"Purgés aux frontières      : {len(samples) - len(train) - len(test) - len(holdout)}")
    for name, part in (("train", train), ("test ", test)):
        print(
            f"  dev/{name} : {len(part):>6}  {part.index.min():%Y-%m-%d} → "
            f"{part.index.max():%Y-%m-%d}  |  {_distribution(part)}"
        )
    print(
        f"  COFFRE-FORT : {len(holdout):>6}  {holdout.index.min():%Y-%m-%d} → "
        f"{holdout.index.max():%Y-%m-%d}  ({holdout_span_months(data_end, HOLDOUT_START):.1f} "
        f"mois, labels non affichés, verrouillé)"
    )
    print(f"Écrit : {dev_path}")
    print(f"Écrit : {holdout_path} (lecture seule)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
