# GOLDSIGHT

Estimation **honnête et calibrée** de la probabilité que le gold (XAU/USD) monte ou
descende sur les 4 prochaines heures (bougies H1).

> **Pivot (après la phase 2)** : la direction n'étant pas prévisible (baselines non battues),
> on prédit désormais l'**ampleur** du mouvement sur 4 h : « notable » ou « calme ». Outil d'analyse et d'expérimentation :
**pas de conseil d'investissement, pas d'exécution automatique d'ordres.**

Le cahier des charges complet est dans [`CLAUDE.md`](CLAUDE.md).

## État d'avancement

| Phase | Contenu | État |
|---|---|---|
| 0 | Mise en place, source de données | ✅ |
| 1 | Données propres, features, labels, tests anti-fuite | ✅ |
| 2 | Baselines + LightGBM, walk-forward | ✅ verdict : ne bat pas les baselines |
| Pivot | Ampleur du mouvement (notable / calme) vs persistance | ✅ verdict : bat la persistance (marge faible au-delà de « persistance + heure ») |
| 3 | Seuil, frais, calibration, backtest | ⏳ |
| 4 | Robustesse, verdict intermédiaire | — |
| 5 | Application V1 (FastAPI + React) | — |
| 6 | Test démo 1 semaine | — |

## Démarrage

Prérequis : [uv](https://docs.astral.sh/uv/), Docker (pour PostgreSQL) et, sur macOS,
`brew install libomp` (runtime OpenMP requis par LightGBM).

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

Construire le jeu de données (phase 1) :

```bash
uv run goldsight-build                       # brut → nettoyage → features → labels → Parquet
uv run goldsight-build --threshold 0.0005    # autre seuil de zone neutre
```

```python
from goldsight.dataset import load_dataset
from goldsight.split import split_train_test

dev, meta = load_dataset()            # 2016 → juin 2025 uniquement (jamais le coffre-fort)
train, test = split_train_test(dev)   # train < 2023, test 2023 → juin 2025, purgé
```

Entraîner et évaluer (phase 2), puis consulter les essais dans MLflow :

```bash
uv run goldsight-train                                        # ~1 min, écrit reports/phase2.md
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db      # http://127.0.0.1:5000
```

Pivot « ampleur » (écrit `reports/magnitude.md`), puis l'ablation post-hoc :

```bash
uv run goldsight-train-magnitude                  # seuil « notable » = médiane du train
uv run goldsight-train-magnitude --quantile 0.6   # autre définition de « notable »
uv run python -m goldsight.magnitude.ablation     # d'où vient l'avantage (train seulement)
```

## Structure

```
src/goldsight/
  config.py          chemins, horizon, seuil, dates du coffre-fort, URL de la base
  db.py              connexion PostgreSQL
  data/
    sources.py       yfinance (GC=F) et Dukascopy (XAU/USD) → schéma standard UTC
    quality.py       contrôles UTC, alignement, OHLC, trous (week-end / pause / autres)
    storage.py       Parquet brut immuable + métadonnées de provenance
    cleaning.py      retrait des bougies invalides et « plates » (cotations fantômes)
    fetch.py         CLI goldsight-fetch
  features/
    indicators.py    45 features causales (rendements, MM, RSI, MACD, stoch, ATR, range,
                     volatilité réalisée multi-fenêtres, Parkinson, saisonnalité horaire…)
    labels.py        cible close(T+4 h) par horodatage exact → hausse / baisse / neutre
    leakage.py       détecteur générique de fuite du futur (troncature + perturbation)
  models/
    evaluation.py    métriques honnêtes + IC bootstrap en blocs hebdomadaires
    baselines.py     hasard, classe majoritaire, tendance MM200
    estimators.py    logistique, LightGBM et leurs petites grilles déclarées à l'avance
    walk_forward.py  validation glissante purgée (2018 → 2022) dans le train
    tracking.py      MLflow (SQLite locale mlflow.db par défaut)
    train.py         CLI goldsight-train : protocole complet + rapport + verdict
  magnitude/         pivot « ampleur »
    target.py        notable / calme, seuil = quantile du train de chaque pli
    baselines.py     majoritaire, persistance (4 mesures), saisonnalité horaire, persistance + heure
    evaluation.py    AUC, log-loss, Brier, ECE + fiabilité, comparaisons appariées bootstrap
    models.py        logistique (log des volatilités) et LightGBM binaires
    train.py         CLI goldsight-train-magnitude : protocole + rapport + verdict
    ablation.py      ablation post-hoc des groupes de features (train seulement)
  split.py           découpage chronologique purgé, garde-fou anti-coffre-fort
  dataset.py         pipeline complet, sauvegarde, load_dataset / load_holdout, CLI goldsight-build
  backtest/  api/   (phases suivantes)
tests/               pytest ; `-m network` pour les tests qui touchent Internet
reports/             rapports de résultats versionnés (phase2, magnitude, ablation)
data/raw|interim|processed|holdout       données locales (git-ignorées)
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

Les prix sont côté **bid** ; le spread sera estimé en phase 3 (téléchargement ask possible
via `fetch_dukascopy(..., offer_side="ask")`).

## Jeu de données : résultats de la phase 1

### Convention temporelle

La bougie `T` (horodatée à son ouverture) est connue à sa **clôture**, à T+1 h : c'est le
moment de décision. Ses features n'utilisent que les bougies ≤ T. La cible est le close de
la bougie `T+4 h`, connu 4 heures plus tard. `rendement = close(T+4h)/close(T) − 1` ;
au-delà de ±seuil → hausse / baisse, sinon neutre (bornes incluses).

### Chiffres (Dukascopy 2016 → nov. 2026)

| Étape | Bougies / échantillons |
|---|---|
| Brut | 64 546 |
| Retirées au nettoyage (bougies plates, volume ~0) | 47 |
| Abandonnées : bougie T+4 h inexistante (pause, week-end, férié) | 4 728 |
| Abandonnées : préchauffage des indicateurs (MM200) | 188 |
| **Échantillons complets** | **59 583** (32 features) |
| Purgés aux frontières (cible de l'autre côté) | 3 |

| Segment | Période | Échantillons | hausse / baisse / neutre |
|---|---|---|---|
| dev / train | 2016-01-14 → 2022-12-30 | 38 128 | 43,5 % / 42,1 % / 14,4 % |
| dev / test | 2023-01-02 → 2025-06-30 | 13 661 | 46,0 % / 40,4 % / 13,6 % |
| 🔒 coffre-fort | 2025-07-01 → 2026-11-30 (17 mois) | 7 791 | *non affiché* |

Seuil neutre **provisoire** : 0,04 % (≈ 2 × un spread typique) ; il sera fixé en phase 3
avec le spread mesuré. Contrôle de bon sens sur le train : aucune feature n'a une corrélation
de rang avec le rendement futur supérieure à 0,016 en valeur absolue (une valeur élevée
trahirait une fuite ; une valeur aussi faible annonce aussi un signal, s'il existe, ténu).

### Anti-triche (CLAUDE.md §4.3)

- **Fuite du futur** : `tests/test_leakage.py` vérifie toutes les features par troncature
  (recalcul sur le passé seul) et par perturbation (futur remplacé par du bruit), sur
  données synthétiques, avec trous, et sur un extrait réel. Une contre-épreuve vérifie que le
  détecteur attrape bien 4 fuites volontaires (`shift(-1)`, fenêtre centrée, moyenne globale,
  `bfill`). Toute nouvelle feature doit passer par `find_leaky_features`.
- **Découpage** : chronologique, sans mélange, avec **purge** : un échantillon n'appartient à
  un segment que si son entrée T **et** sa cible T+4 h y sont.
- **Normalisation** : aucune dans le jeu de données ; elle sera apprise sur le train de
  chaque pli en phase 2.

## Modèles : résultats de la phase 2

Rapport complet : [`reports/phase2.md`](reports/phase2.md). Protocole : sélection de la
configuration par validation glissante **dans le train** (log-loss moyen, 4 configs par
famille déclarées à l'avance), puis **une seule** évaluation sur le dev-test (2023 → juin
2025). Critères de verdict écrits dans le code avant l'exécution. Résultats déterministes
(deux exécutions → chiffres identiques).

| Dev-test | Accuracy | vs majoritaire (IC 95 %) | Acc. signaux | Direction des signaux | Log-loss |
|---|---|---|---|---|---|
| Hasard | 43,1 % | −3,0 % | 43,1 % | 49,8 % | — |
| **Toujours hausse** | **46,0 %** | 0 | **46,0 %** | **52,7 %** | 0,996 (climatologie) |
| Tendance MM200 | 44,5 % | −1,5 % | 44,5 % | 51,6 % | — |
| Logistique (C=0,01) | 45,0 % | −1,0 % [−2,5 ; +0,5] | 45,0 % | 51,8 % | 0,979 |
| LightGBM (7 feuilles, 150 arbres) | 45,3 % | −0,7 % [−2,4 ; +1,1] | 45,3 % | 52,3 % | 0,979 |

**Verdict : NON, aucun modèle ne bat les baselines.** Ni l'accuracy globale ni celle des
signaux ne dépassent « toujours hausse » ; les intervalles de confiance contiennent 0 et
penchent du côté négatif. En validation glissante, l'avantage moyen (+0,3 à +1,1 point) ne
tient que sur 3 plis sur 5.

Points à garder en tête (hypothèses, **non vérifiées**) :
- le log-loss des deux modèles est meilleur que la climatologie (0,979 contre 0,996) alors
  que la direction n'est pas mieux prédite : les probabilités contiennent peut-être une
  information sur l'**amplitude** (neutre ou non, régime de volatilité) plutôt que sur le
  sens. Le décalage de distribution entre train (43,5 % de hausse) et dev-test (46 %)
  pénalise aussi la climatologie. À examiner en phase 3 **en validation glissante dans le
  train**, pas sur le dev-test ;
- les modèles prédisent presque toujours hausse ou baisse (couverture ~99,5 %) : le choix
  d'un seuil de probabilité pour émettre un signal relève de la phase 3 (calibration).

## Pivot « ampleur » : résultats

Rapports : [`reports/magnitude.md`](reports/magnitude.md) (verdict, calibration, matrices
de confusion) et [`reports/magnitude_ablation.md`](reports/magnitude_ablation.md).

**Cible** : `notable` si |close(T+4h)/close(T) − 1| > seuil, seuil = médiane des ampleurs du
train (**0,161 %** sur 2016-2022, ≈ 4 × le seuil neutre provisoire), recalculé dans chaque pli.
Même rigueur qu'en phase 2 : coffre-fort jamais touché, sélection en validation glissante
dans le train, **une** évaluation sur le dev-test, critères déclarés avant l'exécution.
13 features de volatilité ajoutées (volatilité réalisée 4/12/48/240 h, ATR 4/48, Parkinson,
ratios de régime, |rendements| récents, volatilité saisonnière de l'heure courante et des 4
heures suivantes), toutes validées par les tests anti-fuite.

| Dev-test (2023 → juin 2025) | AUC | Log-loss | Accuracy | ECE |
|---|---|---|---|---|
| Majoritaire | 0,500 | 0,693 | 47,0 % | — |
| Saisonnalité horaire | 0,641 | 0,660 | 59,7 % | 0,030 |
| Persistance (ATR 14 h, meilleure des 4 mesures en validation) | 0,590 | 0,678 | 55,9 % | 0,019 |
| **Persistance + heure** | **0,683** | **0,637** | **63,7 %** | 0,025 |
| Logistique | 0,693 | 0,631 | 64,6 % | 0,018 |
| LightGBM | 0,698 | 0,627 | 64,7 % | 0,021 |

**Verdict : OUI, on bat la persistance**, sur les 3 critères (ΔAUC +0,10 à +0,11, IC 95 %
entièrement positif ; log-loss meilleur ; 5 plis / 5). **Et aussi « persistance + heure »**,
mais de peu : ΔAUC +0,009 (logistique) à +0,015 (LightGBM), +1 point d'accuracy, IC > 0,
4 plis / 5. Probabilités bien calibrées (ECE ≈ 0,02).

Ce qu'il faut en retenir honnêtement :
- l'essentiel de l'écart avec la persistance seule vient de la **saisonnalité horaire** :
  l'ampleur médiane sur 4 h varie d'un facteur 4 selon l'heure (0,07 % à 19 h UTC, 0,28 % à
  11 h UTC, fenêtre de l'ouverture de New York). Une volatilité récente « ignore » l'heure qui
  vient ; à heure fixe elle redevient informative (Spearman 0,24) ;
- l'ablation (post-hoc, train seulement) montre que **les 32 features techniques d'origine
  n'apportent rien** : « volatilité + heure » (18 features) fait aussi bien que les 45. Le petit
  plus sur « persistance + heure » vient de la combinaison de plusieurs fenêtres de volatilité :
  utile, mais classique (esprit des modèles HAR) ;
- prédire l'ampleur **ne dit rien du sens** : la valeur pratique (taille de position, stop,
  « ne pas trader quand c'est calme ») reste à démontrer par un backtest avec frais (phase 3).

## 🔒 Le coffre-fort (holdout)

Les données à partir du **1ᵉʳ juillet 2025** (`HOLDOUT_START` dans `config.py`) sont mises
de côté pour **un seul** test final, quand le modèle et tous ses réglages seront figés.
Les regarder avant, même « pour voir », contaminerait chaque décision suivante.

- Fichier séparé `data/holdout/dataset_holdout.parquet`, en **lecture seule**.
- `load_dataset()` ne renvoie jamais le coffre-fort ; `assert_no_holdout(df)` lève une
  erreur si une entrée **ou une cible** touche la période : à appeler en tête de tout code
  d'entraînement ou d'analyse (phases 2-4).
- `load_holdout(raison)` refuse de s'ouvrir sans
  `GOLDSIGHT_UNLOCK_HOLDOUT=TEST-FINAL-MODELE-FIGE`, et consigne chaque ouverture (date,
  utilisateur, commit, raison) dans `data/holdout/ACCESS_LOG.txt`.
- `goldsight-build` n'affiche jamais la répartition des labels du coffre-fort.
- Limite connue : le fichier brut contient aussi cette période. **Règle d'équipe : aucune
  analyse directe du brut postérieure au 2025-07-01.**

## Conventions d'équipe

- Commits : [Conventional Commits](https://www.conventionalcommits.org/fr/)
  (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`, `ci:`).
- Code typé, commenté en français ; `ruff` + `black` (ligne 100) appliqués par pre-commit.
- La CI GitHub Actions lance lint + format + tests (avec un PostgreSQL de service) et
  construit l'image Docker à chaque push.
- Les règles anti-triche (CLAUDE.md §4.3) sont relues par au moins deux personnes.
