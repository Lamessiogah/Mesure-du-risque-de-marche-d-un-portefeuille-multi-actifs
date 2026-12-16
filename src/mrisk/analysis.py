"""Analyses complémentaires : statistiques descriptives, contributions au risque, stress tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def descriptive_stats(returns: pd.DataFrame) -> pd.DataFrame:
    """Statistiques annualisées et tests de normalité (Jarque-Bera)."""
    out = pd.DataFrame({
        "rendement_annualise": (1 + returns).prod() ** (252 / len(returns)) - 1,
        "volatilite_annualisee": returns.std() * np.sqrt(252),
        "asymetrie": returns.skew(),
        "kurtosis_excès": returns.kurtosis(),
        "pire_jour": returns.min(),
        "meilleur_jour": returns.max(),
    })
    out["jarque_bera_p"] = [stats.jarque_bera(returns[c]).pvalue for c in returns]
    cum = (1 + returns).cumprod()
    out["perte_max_cumulee"] = (cum / cum.cummax() - 1).min()
    return out


def euler_contributions(R: np.ndarray, w: np.ndarray, level: float, names) -> pd.DataFrame:
    """Contributions au risque (allocation d'Euler), sommant exactement au risque total.

    - VaR normale : CVaR_i = w_i * (Sigma w)_i / sigma_p * z
    - ES historique : CES_i = E[-w_i r_i | L >= VaR], moyenne sur les scénarios de queue
    """
    cov = np.cov(R.T, ddof=1)
    sigma = np.sqrt(w @ cov @ w)
    z = stats.norm.ppf(level)
    c_var = w * (cov @ w) / sigma * z
    losses = -(R @ w)
    tail = losses >= np.quantile(losses, level)
    c_es = (-(R[tail] * w)).mean(0)
    df = pd.DataFrame({"poids": w, "contrib_VaR_normale": c_var, "contrib_ES_historique": c_es},
                      index=list(names))
    df["part_VaR"] = df["contrib_VaR_normale"] / df["contrib_VaR_normale"].sum()
    df["part_ES"] = df["contrib_ES_historique"] / df["contrib_ES_historique"].sum()
    # VaR individuelle (actif détenu seul, même montant) => mesure du bénéfice de diversification
    df["VaR_isolee"] = w * np.sqrt(np.diag(cov)) * z
    return df


def stress_replay(returns: pd.DataFrame, w: np.ndarray, episodes: dict, value: float) -> pd.DataFrame:
    """Rejoue des épisodes historiques sur le portefeuille (poids constants)."""
    port = returns @ w
    rows = []
    for name, (a, b) in episodes.items():
        r = port.loc[a:b]
        assets = (1 + returns.loc[a:b]).prod() - 1
        rows.append({
            "episode": name, "debut": a, "fin": b, "jours": len(r),
            "perf_portefeuille": (1 + r).prod() - 1,
            "perte_USD": -((1 + r).prod() - 1) * value,
            "pire_jour": r.min(), "date_pire_jour": r.idxmin().date(),
            **{f"perf_{k}": v for k, v in assets.items()},
        })
    return pd.DataFrame(rows)
