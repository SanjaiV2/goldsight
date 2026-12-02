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
| 3 | Valeur pratique après frais (backtest filtre + dimensionnement) | ✅ verdict : **pas d'avantage exploitable** |
| 4 | Robustesse, verdict intermédiaire | — |
| 5 | Application : radar de volatilité (FastAPI + React), journal, résolution auto | ✅ |
| 6 | Test en direct 7 jours (calibration live) | ⏳ en cours |
| 6 bis | Trading papier en direct (règle simulée, frais, verdict 7 jours) | ✅ module prêt |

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

Phase 3 (backtest frais compris ; nécessite le brut ask, jusqu'au début du coffre-fort) :

```bash
uv run goldsight-fetch --source dukascopy --offer-side ask --start 2016-01-01 --end 2025-07-01
uv run goldsight-backtest                         # ~15 s, écrit reports/phase3.md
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
  backtest/
    costs.py         spread mesuré bid/ask bougie par bougie, swap au rollover 17 h NY
    engine.py        une position à la fois, P&L net, drawdown, aléatoire à nombre de trades égal
    strategies.py    4 règles directionnelles simples déclarées à l'avance
    experiment.py    CLI goldsight-backtest : filtre (a) et dimensionnement (b), verdict
  paper/             trading papier en direct (règle, frais, journal, verdict, API, rapport)
  radar/
    model.py         modèle de production + vérification de calibration (goldsight-train-radar)
    live.py          bougies Dukascopy en direct, closes uniquement, features de la dernière
    journal.py       journal PostgreSQL, résolution T+4 h, test 7 jours, bilan verrouillé
    api.py           FastAPI + APScheduler + service de l'interface (goldsight-radar)
  split.py           découpage chronologique purgé, garde-fou anti-coffre-fort
  dataset.py         pipeline complet, sauvegarde, load_dataset / load_holdout, CLI goldsight-build
tests/               pytest ; `-m network` pour les tests qui touchent Internet
reports/             rapports de résultats versionnés (phase2, magnitude, ablation, phase3)
frontend/            interface React + TypeScript + Vite + Tailwind (Lightweight Charts)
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

## Phase 3 : valeur pratique après frais

Rapport complet : [`reports/phase3.md`](reports/phase3.md).

**Coûts mesurés** : spread Dukascopy (ask − bid, bougie par bougie, 2016 → juin 2025)
médian **1,96 bp** (0,33 $), moyen 2,30 bps, 95e centile 3,65 bps, plus large à la pause
quotidienne (20-21 h UTC). Swap : 1,5 bp par rollover (17 h New York), ×3 le mercredi.
Coût moyen réel par trade ≈ **2,1 à 2,5 bps**. Scénario stressé : frais ×2.

**Protocole** : 4 règles directionnelles simples (tendance MM200, momentum 24 h, retour à la
moyenne 4 h, toujours long), une position à la fois (entrée à T, sortie à T+4 h).
Prédictions d'ampleur toujours hors échantillon : validation glissante 2018-2022 dans le
train, puis une évaluation sur le dev-test. Modèle du pivot réutilisé sans retouche.
8 tests principaux avec correction de Bonferroni (α = 0,05/8), critères déclarés avant.

| | 2018-2022 (validation glissante) | Dev-test 2023 → juin 2025 |
|---|---|---|
| Gain **brut** par trade des règles | −0,03 à +0,36 bp | −0,4 à +1,7 bp (rallye du gold) |
| Frais par trade | ≈ 2,5 bps | ≈ 2,1 bps |
| (a) Filtre « notable » vs aléatoire à nombre de trades égal | pire ou égal pour les 4 règles (12e-51e centile) | mieux pour 3/4 sans significativité (meilleur : momentum, 88e centile, IC du gain/trade [−2,2 ; +2,7] bps) |
| (a) Meilleur résultat net du filtre | négatif chaque année, pour chaque règle | momentum : +3,5 % sur 2,5 ans (non significatif) ; −42,5 % si frais ×2 |
| (b) Dimensionnement ∝ 1/ampleur prédite | écart-type/trade −27 % ; drawdown non réduit | idem |

**Verdict : NON, pas d'avantage exploitable après frais.** Aucun des 8 tests ne passe.

- Sans information sur la direction, l'espérance brute d'un trade est ≈ 0 et les frais
  (≈ 2 bps) la rendent négative. Savoir qu'**il va y avoir du mouvement** ne dit pas dans
  quel sens : le filtre ne fait pas mieux que de choisir ses trades au hasard.
- Le dimensionnement par l'ampleur prédite remplit sa fonction de **gestion du risque**
  (écart-type par trade −27 %, contre −5 à −12 % avec l'ATR) mais ne change ni le signe
  de l'espérance ni le drawdown, qui est dicté par l'accumulation des frais.
- **Correction de méthode consignée** : la première exécution comparait le filtre à un
  hasard gardant la même *proportion de signaux*, qui prenait ~40 % de trades en plus et
  payait donc plus de frais ; le filtre le « battait » mécaniquement. Corrigé (même
  *nombre de trades*) avant toute conclusion ; aucun modèle ni réglage modifié.
- Conformément à CLAUDE.md §9 : **pas d'argent réel**. Le coffre-fort reste scellé ; il n'y
  a rien à confirmer dessus tant qu'aucune stratégie ne passe les critères en dev.

## Application : radar de volatilité du gold

Puisque rien ne survit aux frais en trading (phase 3), l'appli est un **outil de risque** : elle
affiche la probabilité calibrée d'un **mouvement notable** (> 0,161 % en 4 h, dans un sens
ou dans l'autre) — **jamais une direction, aucun conseil d'achat ou de vente**.

### Lancer l'appli

Prérequis : données téléchargées et jeu construit (voir *Démarrage*), puis le modèle :

```bash
uv run goldsight-train-radar        # entraîne + vérifie la calibration → models_store/radar.joblib
```

**Avec Docker (recommandé)** — PostgreSQL + API + interface dans un seul service :

```bash
docker compose up -d --build        # http://localhost:8000
docker compose logs -f app          # suivre la tâche horaire
docker compose down                 # arrêter (le journal reste dans le volume pgdata)
```

**Sans Docker (développement)** :

```bash
docker compose up -d db                                 # PostgreSQL sur localhost:5433
uv run goldsight-radar                                  # API sur http://127.0.0.1:8000
cd frontend && npm install && npm run dev               # interface sur http://localhost:5173
```

Variables utiles : `RADAR_AUTO_PREDICT=0` (pas de prévision horaire automatique, seulement à
l'affichage), `RADAR_SCHEDULER=0` (pas de tâche horaire), `RADAR_PORT`.

### Ce que fait l'appli

- **Direct** : récupère les bougies H1 Dukascopy (même source que l'entraînement), garde
  uniquement les bougies **closes**, calcule les 18 features « volatilité + heure », renvoie
  P(notable) et la référence « persistance » (ATR 14 h). Pas de prévision marché fermé.
- **Journal (PostgreSQL)** : une ligne par bougie (affichage ou tâche horaire), jamais
  rétroactive, jamais sur la période du coffre-fort.
- **Résolution automatique (APScheduler, chaque heure à hh:03)** : close réel de la bougie
  T+4 h (horodatage exact) → ampleur, notable/calme réalisé ; bougie absente → « non comptée ».
- **Test 7 jours** : bouton de lancement, compte à rebours « J+3 / 7 », **bilan verrouillé**
  (HTTP 423) jusqu'à la fin ; bilan = Brier modèle vs persistance vs « toujours 50 % »,
  calibration, décisions justes.
- **Tableau de bord** : jauge, graphique (clôtures, pas de chandeliers vert/rouge pour ne pas
  suggérer de direction), journal prédiction vs réalité, **courbe de calibration en direct**.

### Modèle de production

LightGBM (7 feuilles, 500 arbres) sur les 18 features « volatilité + heure », entraîné sur
toute la période de développement (≤ juin 2025). Calibration vérifiée hors échantillon
(validation glissante annuelle 2019 → juin 2025) : AUC 0,686 (persistance 0,589),
ECE **0,014**. Une calibration de Platt a été testée honnêtement (apprise sur les années
passées seulement) : elle **dégradait** l'ECE (0,018) → règle déclarée : non retenue, la sortie
brute (vérifiée calibrée) est utilisée. AUC par année : 0,65 à 0,70, stable.

## Trading papier en direct (onglet « Trading papier »)

Tester **en direct, sans argent réel**, si une règle simple est rentable après frais. Module
`src/goldsight/paper/`, branché à côté du radar : ses propres tables (`paper_sessions`,
`paper_decisions`), sa propre session de 7 jours, son propre verdict verrouillé. Le radar, son
journal et son test de calibration ne sont pas modifiés (`PAPER_TRADING=0` le désactive).

**Règle** (réglable au lancement puis **figée** dans la session) : à chaque bougie H1 close, si
P(notable) ≥ **60 %**, position simulée dans le sens du rendement des **24** dernières bougies
(la règle `momentum_24h` de la phase 3), entrée au close de T, sortie au close de T+4 h, **une
position à la fois**. Taille `fixe`, ou `vol_inverse` / `vol_proportionnelle` (ampleur
prédite, bornée à [0,25 ; 4], exposition moyenne ≈ 1).

**Frais** : spread **1,96 bp** (médiane mesurée en phase 3) + swap 1,5 bp par rollover
(17 h New York, ×3 le mercredi). Le journal affiche le brut ET le net.

**Honnêteté** :
- chaque bougie close est journalisée, tradée ou non : le P&L hypothétique des bougies non
  tradées sert de réservoir pour l'**aléatoire au même nombre de trades** (même règle, mêmes
  frais, seul le choix des moments diffère) ;
- jamais de décision avant le direct (coffre-fort), ni plus d'1 h après la clôture de la
  bougie ; rattrapage au démarrage dans cette limite ; résolution automatique à hh:04 ;
- bougie T+4 h absente → `non_comptee`, comme à l'entraînement ;
- verdict verrouillé (HTTP 423) 7 jours ; critères déclarés dans `paper/journal.py` :
  P1 net > 0, P2 > 95e centile de l'aléatoire, P3 net > 0 avec frais ×2, P4 ≥ 30 trades.

```bash
uv run goldsight-train-paper-sizer   # (option taille selon la volatilité) → models_store/ + MLflow
docker compose up -d --build app     # prise en compte du module (redémarre l'API ~1 min)
uv run goldsight-paper-report        # après les 7 jours : reports/paper.md + run MLflow
```

Modèle d'ampleur (taille) : LightGBM sur log |rendement 4 h|, 18 features du radar ; hors
échantillon 2019 → juin 2025 : Spearman **0,394** contre 0,200 pour la persistance (ATR 14 h) ;
ampleur typique 0,144 %. Ne décide ni du sens ni de l'entrée.

> La phase 3 a montré, sur plusieurs années hors échantillon, qu'aucune règle de ce type ne
> survit aux frais. Ce module le vérifie en direct ; 7 jours (~20-40 trades) ne prouvent rien
> dans un sens comme dans l'autre. **Pas d'argent réel** (CLAUDE.md §9).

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
