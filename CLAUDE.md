# Projet : GOLDSIGHT — prédicteur de direction du gold (XAU/USD) en probabilité honnête

> Projet d'équipe (3 personnes). Objectif : un outil qui, pour le gold en H1, estime la
> **probabilité** que le prix monte ou descende sur les 4 prochaines heures, de façon
> **honnête et calibrée**, puis tester en compte démo pendant 1 semaine.
>
> Claude Code : lis ce fichier en entier avant de coder. Travaille **phase par phase**,
> avec tests à chaque étape. Ne passe à la suite que lorsque la phase est validée.
>
> Règle d'or du projet : **on ne se ment pas à nous-mêmes.** Mieux vaut découvrir qu'on
> n'a pas d'avantage que de croire qu'on en a un et perdre de l'argent réel.

---

## 0. Ce qu'on fait, et ce qu'on ne fait pas

- On **prédit une probabilité** de direction (hausse/baisse) du gold en H1, horizon +4 h.
- On **n'exécute aucun ordre automatiquement** (pas de bot). L'humain décide.
- On **ne donne pas de conseil financier** à des tiers : c'est un outil d'analyse et
  d'expérimentation pour nous.
- On teste d'abord **en compte démo** (argent fictif), jamais en réel tant que le critère
  de réussite (section 9) n'est pas atteint.

**Attente réaliste à inscrire dans le projet :** après frais, un résultat honnête se situe
souvent autour de **50-55 %**. Dépasser ça de façon **stable sur des données jamais vues**
serait déjà excellent et rare. Ce n'est pas un échec d'arriver à ~50 % : c'est une
découverte (le marché est efficace sur cet horizon).

---

## 1. Décisions de cadrage (fixées)

- **Actif** : XAU/USD (gold) uniquement.
- **Unité de temps** : H1 (bougies de 1 heure).
- **Cible** : direction du prix **4 heures plus tard** (close H+4 vs close H0).
- **Zone neutre (no-trade)** : si le mouvement attendu/observé est inférieur à un seuil
  (par défaut : 2 × spread estimé, affiné en phase 3), l'étiquette est **« neutre »** et
  l'appli affiche « pas de signal clair ». On ne force pas un pari sur du bruit.
- **Trois classes** : `hausse`, `baisse`, `neutre`.

---

## 2. Stack technique (vrais outils, niveau pro)

- **Python 3.11+** (langage de l'IA et des données).
- **Gestion du projet** : `uv` ou `poetry` (dépendances reproductibles), `ruff` (lint),
  `black` (format), `pre-commit` (vérifs avant chaque commit).
- **Données / calcul** : `pandas`, `numpy`, `pyarrow` (stockage Parquet rapide).
- **Indicateurs techniques** : `pandas-ta` (ou calcul maison documenté).
- **Modèle** : `scikit-learn` + **`lightgbm`** (gradient boosting : solide, rapide,
  idéal sur données tabulaires). Régression logistique gardée comme **référence** à battre.
- **Calibration** : `sklearn.calibration` (CalibratedClassifierCV, courbes de fiabilité,
  Brier score).
- **Suivi des expériences** : **MLflow** — chaque entraînement enregistre ses paramètres,
  ses scores et le modèle. On garde une trace de tout ce qu'on essaie (pro, et précieux
  pour comparer honnêtement les versions).
- **Backtest** : moteur maison (contrôle total), testé par `pytest`.
- **Base de données** : **PostgreSQL** + **SQLAlchemy** (le journal des prédictions et
  des résultats vit ici, pas dans un fichier fragile).
- **Planificateur** : **APScheduler** — tâche automatique qui, chaque heure, résout les
  prédictions arrivées à échéance (✅/❌) sans intervention humaine.
- **API / backend** : **FastAPI** + **Pydantic** (typage strict des données).
- **Interface** : **React + TypeScript + Vite** + **TailwindCSS**, graphique avec
  **Lightweight Charts** (TradingView) ou **Plotly** — propre et pro.
- **Reproductibilité** : **Docker** + `docker-compose` (app + PostgreSQL), pour que les
  trois membres aient exactement le même environnement.
- **Tests** : `pytest` (dont les tests anti-fuite du futur, obligatoires).
- **CI** : GitHub Actions (lint + tests à chaque push).

> On met de vrais outils, mais pas de gadget inutile : **pas de deep learning au début.**
> Un gradient boosting bien validé bat presque toujours un réseau de neurones mal validé.
> On ajoutera plus lourd seulement si les tests honnêtes montrent que ça apporte vraiment.

---

## 3. Où trouver les données gold H1

- Sources possibles (à tester, prendre celle qui donne un historique long et propre) :
  - **Dukascopy** (historique tick/H1 gratuit, long) ;
  - **MetaTrader 5** (export H1 depuis un broker, via le module `MetaTrader5` Python) ;
  - APIs type **Twelve Data**, **Alpha Vantage**, **Polygon** (quotas gratuits limités).
- **Exigences** : au moins **8-10 ans** d'historique H1, colonnes OHLC (+ volume si dispo),
  horodatage en **UTC**, et bien noter le **fuseau** et les **heures de marché** (le gold
  se traite ~23 h/j du dimanche soir au vendredi soir).
- Sauvegarder les données brutes **non modifiées** (on ne retouche jamais la source), et
  travailler sur des copies.

> ⚠️ L'accès réseau du poste peut être restreint : si un téléchargement direct échoue,
> le signaler clairement et proposer la source alternative, ne pas contourner.

---

## 4. Construction du jeu de données (le plus important)

### 4.1 Features (ce que le modèle « voit »)
Calculer, pour chaque bougie H1, des indicateurs **sans jamais utiliser le futur** :
- rendements passés (1 h, 4 h, 24 h), log-returns ;
- moyennes mobiles (20, 50, 200) et écarts prix/MM ;
- RSI, MACD, stochastique ;
- volatilité (ATR, écart-type des rendements) ;
- position dans le range récent (distance aux plus hauts/plus bas de N heures) ;
- heure de la journée (UTC) et jour de la semaine (le gold bouge différemment selon
  les sessions Asie/Europe/US) ;
- (optionnel) bougies : taille du corps, des mèches.

### 4.2 Label (ce qu'on prédit)
- Pour chaque bougie à l'instant T : regarder le **close à T+4 h**.
- `rendement = close(T+4h) / close(T) - 1`.
- Si `rendement > seuil` → `hausse` ; si `< -seuil` → `baisse` ; sinon → `neutre`.
- Le `seuil` dépend du spread (défini en phase 3).

### 4.3 Règles anti-triche (obligatoires, sinon tout le projet est faux)
- **Aucune fuite du futur** : une feature à l'instant T ne doit utiliser que des données
  **≤ T**. Écrire un test qui le vérifie.
- **Découpage chronologique** : entraînement sur le passé, test sur une période
  **postérieure jamais vue** (ex. entraînement 2015→2023, test 2024→2025).
- **Pas de mélange aléatoire** des lignes (ce serait de la triche sur le temps).
- Normalisation/statistiques calculées **uniquement sur l'entraînement**, puis appliquées
  au test.

---

## 5. Modèle et validation

### 5.1 Références à battre (baselines)
Un modèle n'a d'intérêt que s'il bat :
1. le **hasard** (50 % sur hausse/baisse) ;
2. la **classe majoritaire** (« toujours hausse », car le gold monte à long terme) ;
3. une **règle simple** (ex. « suivre la tendance : si au-dessus de la MM200, prédire
   hausse »).

### 5.2 Validation honnête (walk-forward)
- **Validation glissante** : entraîner sur une fenêtre, tester sur la période suivante,
  avancer, répéter. C'est la seule validation réaliste pour des séries temporelles.
- Mesurer : **accuracy**, mais surtout **accuracy hors échantillon après frais** (phase 6),
  la **matrice de confusion**, et le **taux de couverture** (part du temps où le modèle
  sort un signal non-neutre).
- Comparer systématiquement aux baselines de 5.1.

### 5.3 Calibration des probabilités (ce qui rend l'appli honnête)
- Une sortie « 60 % hausse » doit être vraie **60 % du temps**. Vérifier avec une
  **courbe de fiabilité** et le **Brier score**.
- Calibrer le modèle (Platt / isotonic) si les probabilités sont mal réglées.
- L'appli n'affichera **jamais** une probabilité non calibrée.

---

## 6. Backtest réaliste (frais compris)

- Simuler des trades : sur chaque signal non-neutre, « entrée » au close de T, « sortie »
  à T+4 h.
- **Soustraire le spread** (coût d'entrée/sortie) et, si pertinent, une petite **commission**
  et le **swap** (frais overnight) — à estimer d'après un vrai broker.
- Sortir : nombre de trades, taux de réussite, gain moyen net, somme cumulée, pire perte
  d'affilée (drawdown).
- **Test de robustesse** : le résultat tient-il si on change un peu le seuil, l'horizon,
  la période de test ? Un avantage qui disparaît au moindre changement n'est pas réel.

---

## 7. L'application

### 7.1 Version 1 (prioritaire) : données en direct
- L'utilisateur choisit « Gold / H1 / maintenant ».
- L'appli **récupère les dernières bougies H1** via l'API, calcule les features, passe au
  modèle, et affiche :
  - la **probabilité calibrée** hausse / baisse / neutre ;
  - un **graphique clair** du gold avec les indicateurs clés ;
  - un rappel visible : *« analyse statistique, pas un conseil d'investissement »*.
- Historiser chaque prédiction affichée (pour comparer au résultat réel ensuite).

### 7.2 Version 2 (bonus) : lecture d'un screenshot
- L'utilisateur dépose un **screenshot** de son graphique.
- L'appli lit l'actif/l'unité de temps (OCR) et **récupère les données correspondantes**
  pour analyser (on s'appuie sur les vraies données derrière l'image, pas sur les pixels).
- C'est un confort d'usage, pas le cœur : à faire seulement si la V1 est solide.

> Note honnête : prédire à partir des **pixels** d'un screenshot est moins fiable que
> partir des **données**. On garde donc les données comme moteur, le screenshot comme
> simple porte d'entrée.

---

## 8. Journal des prédictions + test en démo (1 semaine)

### 8.1 Le journal (cœur du test, en base PostgreSQL)
Chaque fois que l'appli produit une probabilité, elle **insère une ligne** avec :

| Colonne | Exemple | Rôle |
|---|---|---|
| `id` | 1 | identifiant |
| `date_heure` | 01/12 14:00 | quand la prédiction est faite |
| `prix_entree` | 2650.3 | prix du gold à cet instant |
| `signal` | hausse / baisse / neutre | le sens prédit |
| `proba` | 61 % | probabilité calibrée affichée |
| `zone` | non-neutre / neutre | a-t-on donné un vrai signal |
| `horizon_cible` | 01/12 18:00 | heure à laquelle on vérifiera (entrée + 4 h) |
| `statut` | en attente / résolu | résolu automatiquement une fois l'heure passée |
| `prix_sortie` | 2655.1 | prix du gold à l'heure cible (rempli auto) |
| `mouvement` | +0,18 % | de combien ça a bougé (réussite large ou de justesse) |
| `resultat` | réussi / échec / non comptée | verdict de la ligne |

### 8.2 Résolution automatique
- **APScheduler** tourne **toutes les heures** : il prend les lignes dont `horizon_cible`
  est passé et encore « en attente », récupère le vrai prix du gold à cette heure, calcule
  `mouvement` et met `resultat` à **réussi** / **échec**.
- Les signaux **neutres** → `resultat = non comptée` (on n'a pas parié).
- Zéro intervention humaine, zéro « au feeling ».

### 8.3 Compte à rebours de la semaine
- Au lancement du test, l'appli enregistre la **date de début** (ex. mardi 14:00) et
  calcule la **date de fin** = **mardi suivant, même heure**.
- En haut de l'écran : « Test en cours — J+3 / 7, bilan dans 4 jours ».
- Le **bilan officiel reste verrouillé** 🔒 jusqu'à la fin des 7 jours (pour ne pas
  conclure sur 3 signaux). Le journal, lui, se remplit en direct et reste consultable.

### 8.4 Bilan de fin de semaine (déverrouillé le mardi suivant)
- **Taux de réussite** global sur les signaux non-neutres (vs 50 % et vs baselines).
- **Calibration en live** : quand l'appli a dit ~60 %, est-ce monté ~60 % du temps ?
- **Couverture** : part du temps avec un signal vs neutre.
- Répartition des réussites par taille de `mouvement` (gros gains ou juste de justesse).

### 8.5 Protocole du compte démo
- Compte **démo** chez un broker (argent fictif), gold uniquement.
- Règles écrites **avant** de commencer : taille de position fixe, seuil de prise de
  signal (ex. ≥ 58 %), nombre de trades max par jour.
- **Aucun passage en argent réel** tant que le critère de la section 9 n'est pas rempli.

> ⚠️ Honnêteté statistique : une semaine donne un **premier aperçu**, pas une preuve.
> Avec peu de signaux (15-30), le résultat peut être un coup de chance. Le juge de paix
> reste le **backtest sur plusieurs années** (phases 2-4) ; la semaine démo le confirme
> ou le contredit en conditions réelles.

---

## 9. Critère de réussite / critère d'arrêt (décidé d'avance)

On considère qu'il y a un **avantage réel** seulement si, **sur données jamais vues et
frais compris** :
- l'accuracy des signaux non-neutres est **nettement au-dessus de 50 %** et au-dessus des
  baselines (section 5.1) ;
- les probabilités sont **bien calibrées** ;
- le résultat **tient** quand on change légèrement les réglages (robustesse) ;
- la semaine démo **confirme** (pas de contradiction flagrante).

Si ces conditions ne sont pas réunies : **conclusion honnête = pas d'avantage exploitable**,
on n'engage pas d'argent réel. Ce résultat est un **succès de méthode**, pas un échec : on
aura construit un vrai pipeline de ML et de backtest propre (excellent pour le CV).

---

## 10. Répartition pour 3 personnes (proposition)
- **Données & backtest** : récupération des données gold, features, anti-fuite, moteur de
  backtest avec frais.
- **Modèle & calibration** : baselines, LightGBM, validation walk-forward, calibration.
- **Appli & démo** : FastAPI + interface, graphique, journal automatique, tableau de bord
  du test démo.
- Les trois se relisent : surtout les **règles anti-triche** (section 4.3), qu'au moins
  deux personnes vérifient.

---

## 11. Plan de développement (phase par phase)

### Phase 0 — Mise en place
- Repo git, environnement Python, structure des dossiers, `pytest`, lint.
- Choix et test de la **source de données** (télécharger un échantillon gold H1, vérifier
  horodatage UTC et continuité).

### Phase 1 — Données propres
- Pipeline : données brutes → nettoyage → features → labels (hausse/baisse/neutre).
- **Tests anti-fuite du futur** (obligatoires) et test de découpage chronologique.

### Phase 2 — Baselines + premier modèle
- Baselines (hasard, classe majoritaire, règle MM200).
- LightGBM + régression logistique, **validation walk-forward**.
- Rapport : accuracy vs baselines, matrice de confusion.

### Phase 3 — Seuil, frais, calibration
- Estimer le spread/frais du gold, fixer le seuil de la zone neutre.
- Backtest réaliste **après frais**.
- Calibrer les probabilités (courbe de fiabilité, Brier).

### Phase 4 — Robustesse
- Tester la sensibilité (seuil, horizon, périodes). Garder seulement ce qui tient.
- Verdict intermédiaire : y a-t-il un signal, oui ou non ?

### Phase 5 — Application V1 (données live)
- FastAPI + interface : signal + proba calibrée + graphique + avertissement.
- Historisation des prédictions.

### Phase 6 — Test démo (1 semaine)
- Brancher un compte démo, appliquer le protocole (section 8), journal automatique.
- Rapport final : calibration en live, résultat net, **verdict** selon la section 9.

### Phase 7 (bonus) — Lecture de screenshot
- Entrée par screenshot (OCR de l'actif/UT → données → analyse).

---

## 12. Règles de travail pour Claude Code
- Une phase à la fois ; à la fin de chaque phase : ce qui marche, les chiffres obtenus,
  les commandes pour tester.
- **Jamais de fuite du futur**, jamais de test sur des données d'entraînement : à vérifier
  par des tests automatiques.
- Toujours comparer aux **baselines** ; un modèle qui ne les bat pas n'a aucune valeur.
- Probabilités **toujours calibrées** avant affichage.
- Code clair, typé, commenté en français ; commits propres par étape.
- En cas de doute méthodologique (fuite possible, biais, résultat trop beau), **s'arrêter
  et le signaler** plutôt que de continuer.
- Ne jamais présenter une sortie du modèle comme une certitude ni comme un conseil
  d'investissement.
