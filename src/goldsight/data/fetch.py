"""CLI : télécharge un échantillon gold H1, vérifie sa qualité, sauvegarde le brut.

Exemples :
    uv run goldsight-fetch --source yfinance --start 2025-10-01 --end 2025-11-01
    uv run goldsight-fetch --source dukascopy --start 2016-01-01 --end 2026-01-01
    uv run goldsight-fetch --source dukascopy --offer-side ask --start 2016-01-01 --end 2025-07-01
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, datetime

from goldsight.data.quality import check_quality
from goldsight.data.sources import SOURCES
from goldsight.data.storage import save_raw


def _date(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=UTC)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", choices=sorted(SOURCES), required=True)
    parser.add_argument("--start", type=_date, required=True, help="AAAA-MM-JJ (UTC, inclus)")
    parser.add_argument("--end", type=_date, required=True, help="AAAA-MM-JJ (UTC, exclu)")
    parser.add_argument("--no-save", action="store_true", help="ne pas écrire dans data/raw/")
    parser.add_argument(
        "--offer-side",
        choices=["bid", "ask"],
        default="bid",
        help="Dukascopy uniquement : côté du carnet (ask sert à mesurer le spread)",
    )
    args = parser.parse_args(argv)
    if args.offer_side == "ask" and args.source != "dukascopy":
        parser.error("--offer-side ask n'existe que pour Dukascopy")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.source == "dukascopy":
        df = SOURCES["dukascopy"](args.start, args.end, offer_side=args.offer_side)
    else:
        df = SOURCES[args.source](args.start, args.end)
    # Le côté ask a son propre nom de source : il ne peut pas être pris pour le brut bid.
    source_name = "dukascopy-ask" if args.offer_side == "ask" else args.source
    report = check_quality(df)
    print(report.summary())

    if not args.no_save:
        path = save_raw(df, source_name, args.start, args.end, offer_side=args.offer_side)
        print(f"Brut sauvegardé : {path}")

    return 0 if report.is_structurally_valid else 1


if __name__ == "__main__":
    sys.exit(main())
