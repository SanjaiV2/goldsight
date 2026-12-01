# Phase 2 — Baselines et premiers modèles

_Généré le 2026-12-01 22:34 UTC (commit `b6cc8e4`), seuil neutre 0.0400% (provisoire), horizon 4 h._

Train : 2016-01 → 2022-12 (validation glissante 2018 → 2022) · Dev-test : 2023-01 → 2025-06 · Coffre-fort : **non touché**.

## Critères de verdict (déclarés avant l'exécution)

```
Un modèle « bat les baselines » sur le dev-test seulement si les TROIS conditions tiennent :
  C1. accuracy > classe majoritaire, avec IC 95 % (bootstrap en blocs hebdo) de l'écart > 0 ;
  C2. accuracy des signaux non-neutres > celle de la meilleure baseline, IC 95 % de l'écart > 0 ;
  C3. log-loss < celui de la climatologie (prédire toujours les fréquences du train).
Et en validation glissante, il doit battre la classe majoritaire sur au moins 4 plis sur 5.
```

## Dev-test (évalué une seule fois par modèle)

| Modèle | Accuracy | vs majoritaire | Bal. acc. | Couverture | Acc. signaux | Dir. signaux | Top 20 % | Log-loss | Brier |
|---|---|---|---|---|---|---|---|---|---|
| baseline hasard | 43.06% | -2.96% | 33.22% | 100.00% | 43.06% | 49.78% | — | — | — |
| baseline majoritaire | 46.02% | +0.00% | 33.33% | 100.00% | 46.02% | 52.67% | 46.02% | 0.9962 | 0.6078 |
| baseline tendance_mm200 | 44.52% | -1.50% | 33.94% | 100.00% | 44.52% | 51.63% | — | — | — |
| logistique | 45.00% | -1.02% | 34.66% | 99.68% | 44.98% | 51.80% | 46.40% | 0.9788 | 0.6009 |
| lightgbm | 45.30% | -0.72% | 34.99% | 99.41% | 45.27% | 52.32% | 47.66% | 0.9791 | 0.6007 |

Climatologie (fréquences du train) : log-loss 0.9962, Brier 0.6078.

**Lecture** : *Acc. signaux* = parmi les prédictions hausse/baisse, part où la vraie classe est la bonne (un mouvement neutre compte comme un échec). *Dir. signaux* = même chose sur le seul signe du rendement. *Top 20 %* = les 20 % de signaux les plus confiants (diagnostic fixé à l'avance, non optimisé).

## Intervalles de confiance et verdict

### logistique — config retenue `{'C': 0.01}`

- C1 accuracy − majoritaire : -1.02%, IC 95 % [-2.46% ; +0.50%] → **NON**
- C2 acc. signaux − meilleure baseline (majoritaire, 46.02%) : IC 95 % [-2.48% ; +0.48%] → **NON**
- C3 log-loss 0.9788 vs climatologie 0.9962 → **OK**
- Validation glissante : bat la majoritaire sur 3/5 plis → **NON**
- **Bat les baselines : NON**

### lightgbm — config retenue `{'num_leaves': 7, 'n_estimators': 150}`

- C1 accuracy − majoritaire : -0.72%, IC 95 % [-2.39% ; +1.13%] → **NON**
- C2 acc. signaux − meilleure baseline (majoritaire, 46.02%) : IC 95 % [-2.43% ; +1.06%] → **NON**
- C3 log-loss 0.9791 vs climatologie 0.9962 → **OK**
- Validation glissante : bat la majoritaire sur 3/5 plis → **NON**
- **Bat les baselines : NON**

## Validation glissante dans le train (moyenne des 5 plis)

| Famille | Config | Log-loss | Accuracy | vs majoritaire | Acc. signaux | Plis > maj. |
|---|---|---|---|---|---|---|
| baseline hasard | `{}` | — | 42.83% | -0.82% | 42.83% | 1/5 |
| baseline majoritaire | `{}` | 1.0030 | 43.65% | +0.00% | 43.65% | 0/5 |
| baseline tendance_mm200 | `{}` | — | 42.31% | -1.34% | 42.31% | 1/5 |
| logistique | `{'C': 0.001}` | 0.9921 | 43.78% | +0.13% | 43.78% | 3/5 |
| logistique | `{'C': 0.01}` | 0.9920 | 43.92% | +0.27% | 43.93% | 3/5 |
| logistique | `{'C': 0.1}` | 0.9929 | 43.96% | +0.31% | 43.95% | 3/5 |
| logistique | `{'C': 1.0}` | 0.9934 | 44.04% | +0.39% | 44.02% | 3/5 |
| lightgbm | `{'num_leaves': 7, 'n_estimators': 150}` | 0.9883 | 44.21% | +0.56% | 44.18% | 3/5 |
| lightgbm | `{'num_leaves': 7, 'n_estimators': 500}` | 0.9912 | 44.69% | +1.04% | 44.67% | 3/5 |
| lightgbm | `{'num_leaves': 31, 'n_estimators': 150}` | 0.9914 | 44.78% | +1.13% | 44.77% | 3/5 |
| lightgbm | `{'num_leaves': 31, 'n_estimators': 500}` | 1.0088 | 44.74% | +1.09% | 44.86% | 3/5 |

## Matrices de confusion (dev-test)

**baseline hasard**

| | prédit baisse | prédit neutre | prédit hausse |
|---|---|---|---|
| vrai baisse | 2732 | 0 | 2781 |
| vrai neutre | 911 | 0 | 950 |
| vrai hausse | 3136 | 0 | 3151 |

**baseline majoritaire**

| | prédit baisse | prédit neutre | prédit hausse |
|---|---|---|---|
| vrai baisse | 0 | 0 | 5513 |
| vrai neutre | 0 | 0 | 1861 |
| vrai hausse | 0 | 0 | 6287 |

**baseline tendance_mm200**

| | prédit baisse | prédit neutre | prédit hausse |
|---|---|---|---|
| vrai baisse | 2269 | 0 | 3244 |
| vrai neutre | 802 | 0 | 1059 |
| vrai hausse | 2474 | 0 | 3813 |

**logistique**

| | prédit baisse | prédit neutre | prédit hausse |
|---|---|---|---|
| vrai baisse | 2385 | 8 | 3120 |
| vrai neutre | 719 | 23 | 1119 |
| vrai hausse | 2534 | 13 | 3740 |

**lightgbm**

| | prédit baisse | prédit neutre | prédit hausse |
|---|---|---|---|
| vrai baisse | 2255 | 11 | 3247 |
| vrai neutre | 771 | 40 | 1050 |
| vrai hausse | 2365 | 29 | 3893 |

## Conclusion

**NON** : aucun modèle ne remplit tous les critères. Sur des données jamais vues, on ne bat pas de façon fiable les baselines simples. C'est un résultat honnête et attendu (CLAUDE.md §0) ; on ne l'a pas forcé en multipliant les essais sur le dev-test.
