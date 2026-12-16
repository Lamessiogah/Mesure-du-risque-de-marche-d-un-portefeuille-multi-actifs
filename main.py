"""Pipeline complet : données -> VaR/ES -> backtesting -> tableaux et graphiques.

Usage :
    python main.py              # utilise le cache data/prices.csv
    python main.py --refresh    # retélécharge les prix depuis Yahoo Finance
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

from mrisk import analysis, backtest, config as C, data, models, plots, reporting  # noqa: E402


def main(refresh: bool = False) -> None:
    for d in (C.RESULTS_DIR, C.FIGURES_DIR, C.TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    tickers = list(C.ASSETS)
    w = np.array([C.WEIGHTS[t] for t in tickers])
    assert abs(w.sum() - 1) < 1e-12

    # 1. Données ---------------------------------------------------------------
    raw = data.load_prices(C.DATA_DIR / "prices.csv", tickers, C.START, C.END, refresh)
    px, quality = data.clean_prices(raw)
    rets = data.compute_returns(px, "simple")
    outliers = data.flag_outliers(rets)
    outliers.to_csv(C.RESULTS_DIR / "rendements_extremes.csv", index=False)
    port = rets @ w
    print(f"Données : {quality['lignes_finales']} séances du {quality['debut']} au {quality['fin']}")

    desc = analysis.descriptive_stats(pd.concat([rets, port.rename("Portefeuille")], axis=1))
    desc.to_csv(C.RESULTS_DIR / "statistiques_descriptives.csv")

    # 2. Prévisions glissantes -------------------------------------------------
    t0 = time.time()
    fc = backtest.rolling_forecasts(rets, w, C.WINDOW, C.LEVELS, n_sims=C.N_SIMS,
                                    lam=C.EWMA_LAMBDA, seed=C.SEED)
    fc.to_csv(C.RESULTS_DIR / "previsions_var_es.csv.gz", index=False, float_format="%.6g")
    print(f"Prévisions : {fc['date'].nunique()} jours x {len(C.MODELS)} modèles en {time.time()-t0:.0f} s")

    # 3. Backtesting -----------------------------------------------------------
    bt = backtest.var_backtest_table(fc[fc["niveau"].isin([0.95, 0.99])])
    bt.to_csv(C.RESULTS_DIR / "backtest_var.csv", index=False)
    es_bt = backtest.es_backtest_table(fc, 0.975)
    es_bt.to_csv(C.RESULTS_DIR / "backtest_es.csv", index=False)
    zones = backtest.rolling_basel_zones(fc, 0.99)
    zone_share = zones.apply(lambda s: s.map(lambda v: backtest.basel_zone(int(v))).value_counts(normalize=True)).T.fillna(0)
    zone_share.to_csv(C.RESULTS_DIR / "feux_bale_parts.csv")
    print(bt[["modele", "niveau", "exceptions", "attendues", "p_uc", "p_ind", "p_cc", "verdict"]].round(3).to_string())
    print(es_bt.round(3).to_string())

    # 4. Risque au dernier jour (fenêtre se terminant le 31/12/2025) ----------
    R_last = rets.to_numpy()[-C.WINDOW:]
    rng = np.random.default_rng(C.SEED)
    latest = []
    for m, lab in C.MODELS.items():
        res = models.MODEL_FUNCS[m](R_last, w, C.LEVELS, n_sims=100_000, rng=rng, lam=C.EWMA_LAMBDA)
        latest.append({"modele": m, "nom": lab,
                       "VaR95": res[0.95][0] * C.PORTFOLIO_VALUE, "VaR99": res[0.99][0] * C.PORTFOLIO_VALUE,
                       "ES975": res[0.975][1] * C.PORTFOLIO_VALUE, "ES99": res[0.99][1] * C.PORTFOLIO_VALUE})
    latest = pd.DataFrame(latest)
    latest.to_csv(C.RESULTS_DIR / "var_es_31dec2025.csv", index=False)
    print(latest.round(0).to_string())

    contrib = analysis.euler_contributions(R_last, w, 0.99, tickers)
    # l'ES historique est décomposée au niveau 97,5 % (niveau FRTB)
    contrib_es = analysis.euler_contributions(R_last, w, 0.975, tickers)
    contrib["contrib_ES_historique"] = contrib_es["contrib_ES_historique"]
    contrib["part_ES"] = contrib_es["part_ES"]
    contrib.to_csv(C.RESULTS_DIR / "contributions_risque.csv")

    stress = analysis.stress_replay(rets, w, C.STRESS_EPISODES, C.PORTFOLIO_VALUE)
    stress.to_csv(C.RESULTS_DIR / "stress_tests.csv", index=False)

    # Convergence Monte-Carlo (fenêtre finale, modèle normal)
    sizes = [500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000]
    analytic = models.parametric_normal(R_last, w, [0.99])[0.99][0]
    rng = np.random.default_rng(C.SEED)
    est = [[models.monte_carlo_normal(R_last, w, [0.99], n_sims=n, rng=rng)[0.99][0] for _ in range(200)]
           for n in sizes]

    # 5. Graphiques ------------------------------------------------------------
    F = C.FIGURES_DIR
    plots.prices_base100(px, {k: v.split(" (")[0] for k, v in C.ASSETS.items()}, F / "01_prix_base100.png")
    plots.distribution(port, F / "02_distribution.png")
    plots.correlations(rets, F / "03_correlations.png", F / "04_correlations_glissantes.png")
    plots.var_panels(fc, C.MODELS, C.PORTFOLIO_VALUE, F / "05_var99_backtest.png")
    plots.cumulative_exceptions(fc, C.MODELS, F / "06_exceptions_cumulees.png")
    plots.basel_heatmap(zones, C.MODELS, F / "07_feux_bale.png")
    plots.risk_contributions(contrib, F / "08_contributions_risque.png")
    plots.mc_convergence(sizes, est, analytic, C.PORTFOLIO_VALUE, F / "09_convergence_mc.png")

    reporting.export_tables(C.TABLES_DIR, C.MODELS, C.ASSETS, desc, bt, es_bt, zone_share, latest, contrib, stress)

    # 6. Résumé machine-lisible -----------------------------------------------
    summary = {
        "qualite_donnees": {k: str(v) for k, v in quality.items()},
        "n_rendements_extremes": len(outliers),
        "periode_backtest": [str(fc["date"].min().date()), str(fc["date"].max().date())],
        "jours_backtest": int(fc["date"].nunique()),
        "nu_student_derniere_fenetre": models.student_dof(R_last @ w),
        "mc_convergence": {str(n): {"moyenne": float(np.mean(e)), "ecart_type": float(np.std(e))}
                           for n, e in zip(sizes, est)},
        "var99_analytique_normale": analytic,
    }
    (C.RESULTS_DIR / "resume.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Terminé.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="retélécharger les prix")
    main(ap.parse_args().refresh)
