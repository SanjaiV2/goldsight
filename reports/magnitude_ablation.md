# Ablation post-hoc (validation glissante dans le train uniquement)

Décidée après le verdict, sans effet sur lui ; dev-test non regardé. Logistique C=0,1, seuil = médiane du train de chaque pli.

| Groupe de features | n | Log-loss | AUC |
|---|---|---|---|
| toutes les features | 45 | 0.6403 | 0.6658 |
| volatilité + heure, jour, trou | 22 | 0.6395 | 0.6655 |
| volatilité + heure | 18 | 0.6392 | 0.6658 |
| sans aucune mesure de volatilité | 28 | 0.6465 | 0.6564 |
