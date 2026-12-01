# Phase 3 — Valeur pratique de la prévision d'ampleur, frais compris

_Généré le 2026-12-01 23:15 UTC (commit `8e26e45`). Coffre-fort non touché._

## Coûts

- Spread mesuré (Dukascopy, bid/ask H1, 2016 → juin 2025) : médiane **1.96 bps** (0.33 $), moyenne 2.30 bps, 95e centile 3.65 bps ; appliqué bougie par bougie (entrée à l'ask pour un achat, rachat à l'ask pour une vente).
- Swap : 1,5 bp par rollover franchi (17 h New York), ×3 le mercredi, longs et shorts.
- Scénario stressé : tous les frais ×2 (compte retail « standard »).

## Correction de méthode (avant conclusion)

Première exécution : « aléatoire de même fréquence » gardait au hasard la même **proportion de signaux** que le filtre. Avec une seule position à la fois, ce hasard prenait ~40 % de trades en plus que le filtre, donc payait plus de frais : le filtre le « battait » mécaniquement. L'intention déclarée étant la même fréquence de trades, l'aléatoire tire désormais **exactement le même nombre de trades** que le filtre parmi les opportunités de la règle. Aucun modèle ni réglage n'a été modifié.

## Critères (déclarés avant l'exécution)

```
8 tests principaux : pour chacune des 4 règles, (a) filtre P(notable) > 0,5 et
(b) dimensionnement par l'ampleur prédite. Correction pour tests multiples (Bonferroni) :
niveau α = 0,05 / 8 = 0.0063. Un test montre un AVANTAGE EXPLOITABLE seulement si, sur
le dev-test :
  E1. gain net total > 0 (bat « ne rien faire ») ET borne basse de l'IC 99.38% du
      gain net moyen par trade > 0 (bootstrap en blocs hebdomadaires) ;
  E2. (a) gain net total au-dessus du quantile 99.38% d'« aléatoire de même
      fréquence » ; (b) Sharpe au-dessus du quantile 99.38% des tailles permutées ;
  E3. en validation glissante 2018-2022, gain net > 0 sur au moins 4 années sur 5 ;
  E4. gain net total encore > 0 avec des frais doublés.
« Avantage exploitable après frais » = au moins un test remplit E1 à E4.
```

## (a) Filtre « mouvement notable prédit » — validation glissante 2018-2022

Gains en % de nominal, cumulés sur la période ; « Brut » = avant frais. Ne rien faire = 0 trade, 0 %.

| Règle | Variante | Trades/an | Brut/trade (bps) | Net/trade (bps) | Net total | Drawdown max | Sharpe |
|---|---|---|---|---|---|---|---|
| tendance_mm200 | tout le temps | 1488 | -0.03 | -2.55 | -189.5 % | 192.2 % | -2.72 |
| tendance_mm200 | filtre notable | 981 | -0.43 | -2.91 | -142.3 % | 145.3 % | -2.12 |
| tendance_mm200 | seulement calme | 750 | +0.15 | -2.67 | -100.1 % | 103.4 % | -3.39 |
| tendance_mm200 | aléatoire, même nombre de trades | 981 | | -2.55 | moy. -124.8 % (filtre au 12% centile) | | |
| momentum_24h | tout le temps | 1488 | +0.21 | -2.31 | -171.7 % | 173.3 % | -2.46 |
| momentum_24h | filtre notable | 981 | +0.19 | -2.28 | -111.8 % | 114.8 % | -1.67 |
| momentum_24h | seulement calme | 750 | -0.06 | -2.88 | -107.6 % | 109.1 % | -3.65 |
| momentum_24h | aléatoire, même nombre de trades | 981 | | -2.31 | moy. -112.9 % (filtre au 51% centile) | | |
| retour_moyenne_4h | tout le temps | 1488 | +0.02 | -2.50 | -186.0 % | 186.7 % | -2.66 |
| retour_moyenne_4h | filtre notable | 981 | -0.27 | -2.75 | -134.6 % | 140.6 % | -2.01 |
| retour_moyenne_4h | seulement calme | 749 | -0.03 | -2.90 | -108.4 % | 109.2 % | -3.68 |
| retour_moyenne_4h | aléatoire, même nombre de trades | 981 | | -2.51 | moy. -122.7 % (filtre au 21% centile) | | |
| toujours_long | tout le temps | 1488 | +0.36 | -2.17 | -161.4 % | 170.2 % | -2.32 |
| toujours_long | filtre notable | 981 | +0.28 | -2.23 | -108.9 % | 115.0 % | -1.63 |
| toujours_long | seulement calme | 750 | +0.34 | -2.43 | -90.7 % | 96.5 % | -3.08 |
| toujours_long | aléatoire, même nombre de trades | 981 | | -2.18 | moy. -106.8 % (filtre au 40% centile) | | |

Sensibilité au seuil de filtre (net total) : tendance_mm200 : p>0.4 → -165.8 %, p>0.6 → -121.3 %, p>0.7 → -51.9 % ; momentum_24h : p>0.4 → -162.4 %, p>0.6 → -102.2 %, p>0.7 → -24.1 % ; retour_moyenne_4h : p>0.4 → -144.5 %, p>0.6 → -73.4 %, p>0.7 → -36.7 % ; toujours_long : p>0.4 → -129.7 %, p>0.6 → -74.1 %, p>0.7 → -53.1 %

## (b) Dimensionnement selon l'ampleur prédite — validation glissante 2018-2022

Exposition moyenne normalisée à 1 sur les trades (comparaison à risque moyen égal).

| Règle | Taille | Net total | Drawdown max | Sharpe | Écart-type/trade (bps) |
|---|---|---|---|---|---|
| tendance_mm200 | constante | -189.5 % | 192.2 % | -2.72 | 36.2 |
| tendance_mm200 | ∝ 1/ATR 14 h (persistance) | -168.0 % | 171.7 % | -2.73 | 32.0 |
| tendance_mm200 | ∝ 1/ampleur prédite (modèle) | -197.5 % | 200.0 % | -3.91 | 26.3 |
| tendance_mm200 | permutée au hasard | | médiane 192.2 % | Sharpe modèle au 0% centile | |
| momentum_24h | constante | -171.7 % | 173.3 % | -2.46 | 36.2 |
| momentum_24h | ∝ 1/ATR 14 h (persistance) | -153.9 % | 156.1 % | -2.50 | 32.0 |
| momentum_24h | ∝ 1/ampleur prédite (modèle) | -179.6 % | 181.2 % | -3.55 | 26.3 |
| momentum_24h | permutée au hasard | | médiane 175.1 % | Sharpe modèle au 0% centile | |
| retour_moyenne_4h | constante | -186.0 % | 186.7 % | -2.66 | 36.3 |
| retour_moyenne_4h | ∝ 1/ATR 14 h (persistance) | -184.5 % | 185.2 % | -2.99 | 32.0 |
| retour_moyenne_4h | ∝ 1/ampleur prédite (modèle) | -183.6 % | 184.5 % | -3.64 | 26.2 |
| retour_moyenne_4h | permutée au hasard | | médiane 188.1 % | Sharpe modèle au 0% centile | |
| toujours_long | constante | -161.4 % | 170.2 % | -2.32 | 36.2 |
| toujours_long | ∝ 1/ATR 14 h (persistance) | -140.4 % | 149.6 % | -2.28 | 31.9 |
| toujours_long | ∝ 1/ampleur prédite (modèle) | -158.6 % | 163.8 % | -3.15 | 26.2 |
| toujours_long | permutée au hasard | | médiane 169.6 % | Sharpe modèle au 0% centile | |

## (a) Filtre « mouvement notable prédit » — dev-test

Gains en % de nominal, cumulés sur la période ; « Brut » = avant frais. Ne rien faire = 0 trade, 0 %.

| Règle | Variante | Trades/an | Brut/trade (bps) | Net/trade (bps) | Net total | Drawdown max | Sharpe |
|---|---|---|---|---|---|---|---|
| tendance_mm200 | tout le temps | 1495 | +1.08 | -0.99 | -36.7 % | 44.4 % | -1.02 |
| tendance_mm200 | filtre notable | 1011 | +1.08 | -0.77 | -19.4 % | 28.1 % | -0.56 |
| tendance_mm200 | seulement calme | 753 | +1.49 | -1.01 | -18.8 % | 29.4 % | -1.23 |
| tendance_mm200 | aléatoire, même nombre de trades | 1011 | | -1.01 | moy. -25.5 % (filtre au 76% centile) | | |
| momentum_24h | tout le temps | 1495 | +1.73 | -0.33 | -12.4 % | 35.2 % | -0.34 |
| momentum_24h | filtre notable | 1011 | +1.97 | +0.14 | +3.5 % | 23.4 % | +0.10 |
| momentum_24h | seulement calme | 753 | +1.26 | -1.22 | -22.9 % | 31.8 % | -1.48 |
| momentum_24h | aléatoire, même nombre de trades | 1011 | | -0.36 | moy. -9.0 % (filtre au 88% centile) | | |
| retour_moyenne_4h | tout le temps | 1495 | -0.39 | -2.45 | -91.2 % | 98.4 % | -2.53 |
| retour_moyenne_4h | filtre notable | 1011 | -1.23 | -3.07 | -77.3 % | 85.3 % | -2.23 |
| retour_moyenne_4h | seulement calme | 752 | +0.04 | -2.47 | -46.2 % | 47.5 % | -2.98 |
| retour_moyenne_4h | aléatoire, même nombre de trades | 1011 | | -2.44 | moy. -61.3 % (filtre au 8% centile) | | |
| toujours_long | tout le temps | 1495 | +1.49 | -0.58 | -21.7 % | 31.7 % | -0.60 |
| toujours_long | filtre notable | 1011 | +1.39 | -0.48 | -12.1 % | 27.1 % | -0.35 |
| toujours_long | seulement calme | 753 | +2.16 | -0.30 | -5.5 % | 13.1 % | -0.36 |
| toujours_long | aléatoire, même nombre de trades | 1011 | | -0.56 | moy. -14.1 % (filtre au 58% centile) | | |

Sensibilité au seuil de filtre (net total) : tendance_mm200 : p>0.4 → -22.6 %, p>0.6 → -28.3 %, p>0.7 → -31.7 % ; momentum_24h : p>0.4 → -13.0 %, p>0.6 → -12.9 %, p>0.7 → -10.8 % ; retour_moyenne_4h : p>0.4 → -81.4 %, p>0.6 → -19.3 %, p>0.7 → -6.5 % ; toujours_long : p>0.4 → -18.6 %, p>0.6 → -17.5 %, p>0.7 → -23.5 %

## (b) Dimensionnement selon l'ampleur prédite — dev-test

Exposition moyenne normalisée à 1 sur les trades (comparaison à risque moyen égal).

| Règle | Taille | Net total | Drawdown max | Sharpe | Écart-type/trade (bps) |
|---|---|---|---|---|---|
| tendance_mm200 | constante | -36.7 % | 44.4 % | -1.02 | 37.4 |
| tendance_mm200 | ∝ 1/ATR 14 h (persistance) | -21.7 % | 26.6 % | -0.65 | 34.5 |
| tendance_mm200 | ∝ 1/ampleur prédite (modèle) | -39.7 % | 43.7 % | -1.51 | 27.3 |
| tendance_mm200 | permutée au hasard | | médiane 46.5 % | Sharpe modèle au 2% centile | |
| momentum_24h | constante | -12.4 % | 35.2 % | -0.34 | 37.4 |
| momentum_24h | ∝ 1/ATR 14 h (persistance) | -9.9 % | 32.9 % | -0.30 | 34.6 |
| momentum_24h | ∝ 1/ampleur prédite (modèle) | -40.3 % | 48.0 % | -1.53 | 27.4 |
| momentum_24h | permutée au hasard | | médiane 36.8 % | Sharpe modèle au 0% centile | |
| retour_moyenne_4h | constante | -91.2 % | 98.4 % | -2.53 | 37.4 |
| retour_moyenne_4h | ∝ 1/ATR 14 h (persistance) | -91.4 % | 95.1 % | -2.74 | 34.7 |
| retour_moyenne_4h | ∝ 1/ampleur prédite (modèle) | -101.6 % | 103.2 % | -3.85 | 27.4 |
| retour_moyenne_4h | permutée au hasard | | médiane 98.2 % | Sharpe modèle au 0% centile | |
| toujours_long | constante | -21.7 % | 31.7 % | -0.60 | 37.3 |
| toujours_long | ∝ 1/ATR 14 h (persistance) | -14.7 % | 35.2 % | -0.44 | 34.5 |
| toujours_long | ∝ 1/ampleur prédite (modèle) | -14.5 % | 30.1 % | -0.55 | 27.2 |
| toujours_long | permutée au hasard | | médiane 36.0 % | Sharpe modèle au 40% centile | |

## Verdict (dev-test)

| Test | E1 | E2 | E3 | E4 | Exploitable |
|---|---|---|---|---|---|
| tendance_mm200 — (a) filtre | ✘ | ✘ | ✘ | ✘ | **NON** |
| tendance_mm200 — (b) dimensionnement | ✘ | ✘ | ✘ | ✘ | **NON** |
| momentum_24h — (a) filtre | ✘ | ✘ | ✘ | ✘ | **NON** |
| momentum_24h — (b) dimensionnement | ✘ | ✘ | ✘ | ✘ | **NON** |
| retour_moyenne_4h — (a) filtre | ✘ | ✘ | ✘ | ✘ | **NON** |
| retour_moyenne_4h — (b) dimensionnement | ✘ | ✘ | ✘ | ✘ | **NON** |
| toujours_long — (a) filtre | ✘ | ✘ | ✘ | ✘ | **NON** |
| toujours_long — (b) dimensionnement | ✘ | ✘ | ✘ | ✘ | **NON** |

## Conclusion

**NON, pas d'avantage exploitable après frais.** Aucun des 8 tests ne remplit les critères. Le filtre « mouvement notable prédit » ne crée pas de gain : sans information sur la direction, un trade en période agitée reste un pari à espérance nulle avant frais, et négative après. Le dimensionnement par l'ampleur prédite réduit bien l'écart-type par trade (−27% en moyenne) mais ne réduit pas le drawdown de façon nette (constante → modèle : tendance_mm200 44.4 → 43.7 % ; momentum_24h 35.2 → 48.0 % ; retour_moyenne_4h 98.4 → 103.2 % ; toujours_long 31.7 → 30.1 %) : avec une espérance négative, le drawdown est dicté par l'accumulation des frais, pas par la variance. Il ne rend aucune règle rentable.
