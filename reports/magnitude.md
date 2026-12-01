# Pivot « ampleur » — mouvement notable vs calme sur 4 h

_Généré le 2026-12-01 22:55 UTC (commit `48d5447`)._

Cible : `notable` si |close(T+4h)/close(T) − 1| > seuil, seuil = quantile 50% des ampleurs du train = **0.1606%** (recalculé dans chaque pli de la validation glissante). Train 2016 → 2022 (validation glissante 2018 → 2022) · dev-test 2023 → juin 2025 · coffre-fort **non touché**.

Part de « notable » : train 50.0%, dev-test 53.0%.

## Critères (déclarés avant l'exécution)

```
Un modèle « bat la persistance » sur le dev-test seulement si :
  V1. AUC modèle − AUC persistance > 0, IC 95 % (bootstrap en blocs hebdo) entièrement > 0 ;
  V2. log-loss persistance − log-loss modèle > 0, IC 95 % entièrement > 0 ;
  V3. en validation glissante, log-loss du modèle < celui de la persistance sur ≥ 4 plis / 5.
Les mêmes critères sont appliqués contre « persistance + heure » (apport au-delà de la
volatilité récente ET de la saisonnalité horaire).
```

## Validation glissante dans le train (moyenne des 5 plis)

| Candidat | Log-loss | AUC | Accuracy | ECE |
|---|---|---|---|---|
| majoritaire | 0.6931 | 0.5000 | 47.6% | 0.0000 |
| saisonnalité horaire | 0.6630 | 0.6327 | 59.1% | 0.0598 |
| persistance abs_logret_4 | 0.6898 | 0.5421 | 53.9% | 0.0551 |
| persistance rv_12 | 0.6906 | 0.5119 | 52.6% | 0.0593 |
| persistance vol_24 | 0.6820 | 0.5513 | 55.5% | 0.0403 |
| persistance atr_14_pct ✅ retenu | 0.6798 | 0.5494 | 55.6% | 0.0369 |
| persistance atr_14_pct + heure | 0.6433 | 0.6580 | 62.2% | 0.0313 |
| logistique {'C': 0.01} | 0.6409 | 0.6660 | 62.7% | 0.0354 |
| logistique {'C': 0.1} ✅ retenu | 0.6403 | 0.6658 | 62.8% | 0.0331 |
| logistique {'C': 1.0} | 0.6404 | 0.6654 | 62.8% | 0.0325 |
| lightgbm {'num_leaves': 7, 'n_estimators': 150} | 0.6429 | 0.6622 | 62.6% | 0.0364 |
| lightgbm {'num_leaves': 7, 'n_estimators': 500} ✅ retenu | 0.6409 | 0.6621 | 62.5% | 0.0309 |
| lightgbm {'num_leaves': 31, 'n_estimators': 150} | 0.6420 | 0.6610 | 62.4% | 0.0294 |
| lightgbm {'num_leaves': 31, 'n_estimators': 500} | 0.6476 | 0.6512 | 62.1% | 0.0357 |

## Dev-test (évalué une seule fois)

| Candidat | AUC | Log-loss | Brier | Accuracy | Bal. acc. | ECE | Prédit notable |
|---|---|---|---|---|---|---|---|
| majoritaire | 0.5000 | 0.6931 | 0.2500 | 47.0% | 50.0% | 0.0000 | 0.0% |
| saisonnalité horaire | 0.6406 | 0.6596 | 0.2338 | 59.7% | 59.3% | 0.0298 | 56.4% |
| persistance atr_14_pct | 0.5899 | 0.6780 | 0.2426 | 55.9% | 55.6% | 0.0187 | 55.3% |
| persistance atr_14_pct + heure | 0.6833 | 0.6373 | 0.2234 | 63.7% | 63.4% | 0.0247 | 56.3% |
| logistique | 0.6926 | 0.6306 | 0.2204 | 64.6% | 64.2% | 0.0180 | 57.6% |
| lightgbm | 0.6984 | 0.6273 | 0.2188 | 64.7% | 64.0% | 0.0207 | 62.8% |

## Comparaisons appariées et verdict (Δ > 0 = le modèle fait mieux)

### logistique

**contre persistance atr_14_pct**

- V1 ΔAUC : +0.1027 [+0.0840 ; +0.1226] → **OK**
- V2 Δlog-loss : +0.0474 [+0.0405 ; +0.0536] → **OK**
- V3 plis gagnés (log-loss) : 5/5 → **OK**
- (info) Δaccuracy : +8.66% [+7.03% ; +10.29%]
- **Bat persistance atr_14_pct : OUI**

**contre persistance atr_14_pct + heure**

- V1 ΔAUC : +0.0093 [+0.0046 ; +0.0142] → **OK**
- V2 Δlog-loss : +0.0067 [+0.0044 ; +0.0090] → **OK**
- V3 plis gagnés (log-loss) : 4/5 → **OK**
- (info) Δaccuracy : +0.86% [+0.30% ; +1.41%]
- **Bat persistance atr_14_pct + heure : OUI**

### lightgbm

**contre persistance atr_14_pct**

- V1 ΔAUC : +0.1085 [+0.0897 ; +0.1284] → **OK**
- V2 Δlog-loss : +0.0507 [+0.0443 ; +0.0569] → **OK**
- V3 plis gagnés (log-loss) : 5/5 → **OK**
- (info) Δaccuracy : +8.80% [+7.19% ; +10.38%]
- **Bat persistance atr_14_pct : OUI**

**contre persistance atr_14_pct + heure**

- V1 ΔAUC : +0.0151 [+0.0095 ; +0.0208] → **OK**
- V2 Δlog-loss : +0.0100 [+0.0071 ; +0.0128] → **OK**
- V3 plis gagnés (log-loss) : 4/5 → **OK**
- (info) Δaccuracy : +1.00% [+0.34% ; +1.65%]
- **Bat persistance atr_14_pct + heure : OUI**

## Matrices de confusion (dev-test, décision à p > 0,5)

**majoritaire**

| | prédit calme | prédit notable |
|---|---|---|
| vrai calme | 6423 | 0 |
| vrai notable | 7238 | 0 |

**saisonnalité horaire**

| | prédit calme | prédit notable |
|---|---|---|
| vrai calme | 3438 | 2985 |
| vrai notable | 2525 | 4713 |

**persistance atr_14_pct**

| | prédit calme | prédit notable |
|---|---|---|
| vrai calme | 3255 | 3168 |
| vrai notable | 2852 | 4386 |

**persistance atr_14_pct + heure**

| | prédit calme | prédit notable |
|---|---|---|
| vrai calme | 3717 | 2706 |
| vrai notable | 2248 | 4990 |

**logistique**

| | prédit calme | prédit notable |
|---|---|---|
| vrai calme | 3691 | 2732 |
| vrai notable | 2105 | 5133 |

**lightgbm**

| | prédit calme | prédit notable |
|---|---|---|
| vrai calme | 3341 | 3082 |
| vrai notable | 1736 | 5502 |

## Calibration (dev-test) — fiabilité par déciles de probabilité

**persistance atr_14_pct**

| Proba moyenne prédite | Fréquence observée | n |
|---|---|---|
| 39.5% | 39.6% | 1367 |
| 44.3% | 45.2% | 1366 |
| 46.7% | 51.0% | 1366 |
| 48.4% | 50.1% | 1366 |
| 50.0% | 48.9% | 1366 |
| 51.6% | 51.6% | 1366 |
| 53.4% | 55.2% | 1366 |
| 55.6% | 55.9% | 1366 |
| 58.5% | 60.7% | 1366 |
| 65.4% | 71.7% | 1366 |

**persistance atr_14_pct + heure**

| Proba moyenne prédite | Fréquence observée | n |
|---|---|---|
| 23.2% | 20.0% | 1367 |
| 36.0% | 37.5% | 1366 |
| 42.4% | 40.5% | 1366 |
| 46.7% | 48.0% | 1366 |
| 50.5% | 53.3% | 1366 |
| 54.0% | 57.8% | 1366 |
| 57.9% | 60.5% | 1366 |
| 62.3% | 66.7% | 1366 |
| 67.3% | 70.3% | 1366 |
| 75.6% | 75.4% | 1366 |

**logistique**

| Proba moyenne prédite | Fréquence observée | n |
|---|---|---|
| 20.3% | 18.5% | 1367 |
| 34.3% | 33.7% | 1366 |
| 41.3% | 42.5% | 1366 |
| 46.6% | 47.2% | 1366 |
| 51.1% | 53.1% | 1366 |
| 55.3% | 58.5% | 1366 |
| 59.5% | 63.3% | 1366 |
| 64.0% | 67.6% | 1366 |
| 69.3% | 69.3% | 1366 |
| 76.9% | 76.0% | 1366 |

**lightgbm**

| Proba moyenne prédite | Fréquence observée | n |
|---|---|---|
| 20.4% | 19.5% | 1367 |
| 34.7% | 31.6% | 1366 |
| 42.8% | 40.6% | 1366 |
| 48.8% | 48.8% | 1366 |
| 53.2% | 51.5% | 1366 |
| 56.9% | 59.2% | 1366 |
| 60.4% | 63.8% | 1366 |
| 64.7% | 67.9% | 1366 |
| 68.8% | 71.5% | 1366 |
| 74.7% | 75.5% | 1366 |

## Conclusion

**OUI, on bat la persistance** (logistique, lightgbm) selon les trois critères. Et on bat aussi « persistance + heure » (logistique, lightgbm) : l'apport va au-delà de la volatilité récente et de la saisonnalité horaire. Prédire l'ampleur ne dit rien du sens : la valeur pratique (taille de position, stop, choix de ne pas trader) reste à démontrer en backtest.
