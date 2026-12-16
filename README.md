# Mesure du risque de marché d'un portefeuille multi-actifs

**VaR historique, paramétrique et Monte-Carlo · Expected Shortfall · Backtesting (Kupiec, Christoffersen, Bâle, Acerbi-Székely)**

📄 **Rapport complet (8 pages) : [`report/rapport.pdf`](report/rapport.pdf)**

Six modèles de VaR/ES à un jour sont réestimés **chaque jour sur une fenêtre glissante de 500 séances**, puis comparés aux pertes réalisées le lendemain sur **2 013 jours hors échantillon** (déc. 2017 – déc. 2025 : Covid-19, choc de taux 2022 et droits de douane 2025 compris). Toutes les données sont des cours réels.

## Résultats clés

| | |
|---|---|
| Portefeuille | 1 M$ : SPY 30 %, EZU 20 %, IEF 30 %, BNO (Brent) 10 %, GLD (or) 10 %, rebalancé chaque jour |
| Données | 2 514 séances (04/01/2016 – 31/12/2025), cours ajustés Yahoo Finance |
| Non-normalité | kurtosis en excès de 14,8 et asymétrie de −0,83 pour le portefeuille ; Jarque-Bera p < 0,001 |
| Modèle retenu | **Simulation historique filtrée (FHS)** : 25 exceptions à 99 % pour 20 attendues (Kupiec p = 0,29), zone verte de Bâle 73 % du temps et jamais rouge, ES validée (Z₂ = −0,18) |
| Risque au 31/12/2025 | VaR 99 % = **11 366 $**, ES 97,5 % = **12 485 $** (FHS) |
| Diversification | −37 % de VaR. Les actions (50 % du capital) portent 76 % de la VaR |

### Backtest de la VaR 99 %, 2 013 jours (20 exceptions attendues)

| Modèle | Exceptions | Kupiec p | Christoffersen p | Couv. cond. p | Verdict |
|---|---:|---:|---:|---:|---|
| Historique | 31 | 0,024 | <0,001 | <0,001 | rejeté |
| Paramétrique normale | 48 | <0,001 | <0,001 | <0,001 | rejeté |
| Paramétrique EWMA (RiskMetrics) | 45 | <0,001 | 0,097 | <0,001 | rejeté |
| Monte-Carlo normal | 49 | <0,001 | <0,001 | <0,001 | rejeté |
| Monte-Carlo Student-t | 41 | <0,001 | <0,001 | <0,001 | rejeté |
| **Historique filtrée (FHS)** | **25** | **0,293** | 0,038 | **0,067** | **partiel** |

Ce qu'il faut retenir :
1. **La normalité sous-estime le risque extrême** : avec la normale, on observe 2,4 % d'exceptions au lieu de 1 %.
2. **Des queues épaisses sans dynamique ne suffisent pas** (Student-t : 41 exceptions). Les pertes arrivent en grappes, et Christoffersen rejette l'indépendance des exceptions pour tous les modèles à volatilité constante.
3. **Il faut à la fois la dynamique de volatilité et les queues empiriques** : c'est ce que fait la FHS (volatilité EWMA et rendements historiques standardisés).
4. **Effet fantôme** de la VaR historique : elle reste figée vers 34 k$ pendant deux ans, puis chute le 7 mars 2022, quand mars 2020 sort de la fenêtre.
5. **La couverture actions/obligations s'inverse en 2022–2023** : la corrélation SPY/IEF devient positive, et IEF perd 17 % en même temps que les actions.

![VaR 99 % et P&L](figures/05_var99_backtest.png)
![Feux de Bâle](figures/07_feux_bale.png)

<details><summary>Autres figures</summary>

![Prix](figures/01_prix_base100.png)
![Distribution](figures/02_distribution.png)
![Corrélations glissantes](figures/04_correlations_glissantes.png)
![Exceptions cumulées](figures/06_exceptions_cumulees.png)
![Contributions](figures/08_contributions_risque.png)
![Convergence MC](figures/09_convergence_mc.png)
</details>

## Méthodes

| Modèle | Principe |
|---|---|
| Historique | quantile empirique des 500 dernières pertes |
| Paramétrique normale | `VaR = −μ + z·σ`, `ES = −μ + σ·φ(z)/(1−α)` |
| Paramétrique EWMA | covariance RiskMetrics, λ = 0,94 |
| Monte-Carlo normal | 10 000 scénarios corrélés par décomposition de Cholesky |
| Monte-Carlo Student-t | t multivariée, ν calibré sur la kurtosis (ν ≈ 4,3), même covariance |
| Historique filtrée (FHS) | rendements dévolatilisés par l'EWMA puis revolatilisés par la vol prévue |

Backtesting : **Kupiec** (POF), **Christoffersen** (indépendance et couverture conditionnelle), **feux tricolores de Bâle** sur 250 jours glissants, test **Z₂ d'Acerbi-Székely** pour l'ES 97,5 % (FRTB).
Analyses complémentaires : décomposition d'Euler de la VaR et de l'ES, convergence Monte-Carlo, stress tests historiques (Covid, 2022, 2018, 2025).

## Structure

```
main.py                  pipeline complet (≈ 30 s)
src/mrisk/
  config.py              univers, poids, fenêtre, niveaux, épisodes de stress
  data.py                téléchargement, nettoyage, alignement, détection des valeurs extrêmes
  models.py              6 modèles de VaR/ES
  backtest.py            prévisions glissantes, Kupiec, Christoffersen, Bâle, Z₂
  analysis.py            statistiques, contributions d'Euler, stress tests
  plots.py, reporting.py figures PNG et tables LaTeX
tests/test_mrisk.py      11 tests unitaires (formules fermées, tests statistiques, absence de biais d'anticipation)
data/prices.csv          cours en cache (exécution hors ligne)
results/                 tous les résultats en CSV (prévisions journalières incluses)
figures/                 graphiques
report/rapport.tex|pdf   rapport
```

## Reproduire

```bash
pip install -r requirements.txt
python main.py            # utilise data/prices.csv
python main.py --refresh  # retélécharge les cours depuis Yahoo Finance
pytest -q
```

## Limites et prolongements

Horizon d'un jour, poids constants, investisseur en dollars (pas de risque de change), λ fixe.
Prolongements : GARCH/DCC, VaR stressée, horizons de liquidité FRTB, copules, version en euros.
