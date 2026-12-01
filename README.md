# GOLDSIGHT

Estimation **honnête et calibrée** de la probabilité que le gold (XAU/USD) monte ou
descende sur les 4 prochaines heures (bougies H1). Outil d'analyse et d'expérimentation :
**pas de conseil d'investissement, pas d'exécution automatique d'ordres.**

Le cahier des charges complet est dans [`CLAUDE.md`](CLAUDE.md).

## État d'avancement

| Phase | Contenu | État |
|---|---|---|
| 0 | Mise en place, source de données | ✅ |
| 1 | Données propres, features, labels, tests anti-fuite | ⏳ |
| 2 | Baselines + LightGBM, walk-forward | — |
| 3 | Seuil, frais, calibration, backtest | — |
| 4 | Robustesse, verdict intermédiaire | — |
| 5 | Application V1 (FastAPI + React) | — |
| 6 | Test démo 1 semaine | — |

## Démarrage

Prérequis : [uv](https://docs.astral.sh/uv/), Docker (pour PostgreSQL).

```bash
uv sync                          # installe Python 3.12 + dépendances figées (uv.lock)
uv run pre-commit install        # active ruff + black avant chaque commit
uv run pytest                    # tests hors-ligne
uv run pytest -m network         # tests réels contre yfinance et Dukascopy
docker compose up -d db          # PostgreSQL 16 sur localhost:5433 (5433 pour ne pas gêner un Postgres local)
uv run python -m goldsight.db    # vérifie la connexion à la base
```

Télécharger les données (sauvegardées dans `data/raw/`, non versionné, jamais écrasé) :

```bash
uv run goldsight-fetch --source dukascopy --start 2016-01-01 --end 2026-12-01   # ~2 min
uv run goldsight-fetch --source yfinance  --start 2026-11-01 --end 2026-12-01   # test rapide
```

La commande affiche un rapport qualité et sort en code 1 si la structure est invalide.

## Structure

```
src/goldsight/
  config.py          chemins, schéma standard, URL de la base
  db.py              connexion PostgreSQL
  data/
    sources.py       yfinance (GC=F) et Dukascopy (XAU/USD) → schéma standard UTC
    quality.py       contrôles UTC, alignement, OHLC, trous (week-end / pause / autres)
    storage.py       Parquet brut immuable + métadonnées de provenance
    fetch.py         CLI goldsight-fetch
  features/  models/  backtest/  api/     (phases suivantes)
tests/               pytest ; `-m network` pour les tests qui touchent Internet
data/raw|interim|processed               données locales (git-ignorées)
```

**Schéma standard des bougies** : index `timestamp` en UTC = heure d'**ouverture** de la
bougie, colonnes `open, high, low, close, volume` en float64, trié, sans doublon.

## Source de données : résultats de la phase 0

### Dukascopy (XAU/USD spot, côté bid) — source retenue

Échantillon téléchargé : 2016-01-01 → 2026-12-01.

| Contrôle | Résultat |
|---|---|
| Bougies H1 | 64 546 (~5 900 / an) |
| Index UTC, trié, sans doublon | ✅ |
| Bougies alignées sur l'heure pile | ✅ 100 % |
| NaN / OHLC incohérent / prix ≤ 0 | 0 / 0 / 0 |
| Trous « week-end » | 547 |
| Trous « pause quotidienne » (~21-22 h UTC) | 2 133 |
| Autres trous | 104, dont : 30 fériés longs (Noël, Nouvel An, Vendredi saint), 66 clôtures anticipées de fériés US (MLK, Memorial Day, 4 juillet, Thanksgiving…), **8 vrais trous d'une seule bougie** en 11 ans |
| UTC vérifié par une 2ᵉ source | ✅ rendements horaires Dukascopy vs GC=F : corrélation maximale à un décalage de **0 h** |

Verdict : historique long, propre et en UTC. **Source de référence du projet.**

### yfinance (GC=F) — test rapide uniquement

- C'est le **future COMEX**, pas le spot XAU/USD (prix légèrement différent, roulements de
  contrat).
- Intraday H1 limité à **~730 jours** glissants : insuffisant pour 8-10 ans.
- Défauts constatés sur novembre 2026 : séance de Thanksgiving **perdue** (33 bougies) et
  4 bougies décalées à **:30** le lendemain (séance courte).

### Points d'attention pour la phase 1

- Le marché a des trous : la cible « close à T+4 h » doit être cherchée **par horodatage**
  (`T + 4 h`), pas par `shift(-4)` (qui sauterait le week-end et mélangerait les horizons).
  Décider quoi faire quand T+4 h tombe dans un trou (probablement : pas de label).
- Les prix sont côté **bid** ; le spread sera estimé en phase 3 (téléchargement ask possible
  via `fetch_dukascopy(..., offer_side="ask")`).

## Conventions d'équipe

- Commits : [Conventional Commits](https://www.conventionalcommits.org/fr/)
  (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`, `ci:`).
- Code typé, commenté en français ; `ruff` + `black` (ligne 100) appliqués par pre-commit.
- La CI GitHub Actions lance lint + format + tests (avec un PostgreSQL de service) et
  construit l'image Docker à chaque push.
- Les règles anti-triche (CLAUDE.md §4.3) sont relues par au moins deux personnes.
