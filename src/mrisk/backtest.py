"""Prévisions glissantes et tests statistiques de backtesting (VaR et ES)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from .models import MODEL_FUNCS


# --------------------------------------------------------------------------- #
# Prévisions hors échantillon sur fenêtre glissante
# --------------------------------------------------------------------------- #
def rolling_forecasts(returns: pd.DataFrame, weights: np.ndarray, window: int, levels,
                      models=None, n_sims: int = 10_000, lam: float = 0.94,
                      seed: int = 42) -> pd.DataFrame:
    """Pour chaque jour t, estime chaque modèle sur [t-window, t-1] et prévoit la VaR/ES de t.

    Aucune information du jour t n'entre dans la prévision (pas de biais d'anticipation).
    Renvoie un DataFrame long : date, modele, niveau, var, es, perte.
    """
    models = list(MODEL_FUNCS) if models is None else models
    R = returns.to_numpy()
    rng = np.random.default_rng(seed)
    losses = -(R @ weights)
    rows = []
    for t in range(window, len(R)):
        win = R[t - window:t]
        for m in models:
            res = MODEL_FUNCS[m](win, weights, levels, n_sims=n_sims, rng=rng, lam=lam)
            for a, (v, e) in res.items():
                rows.append((returns.index[t], m, a, v, e, losses[t]))
    return pd.DataFrame(rows, columns=["date", "modele", "niveau", "var", "es", "perte"])


# --------------------------------------------------------------------------- #
# Tests sur la VaR
# --------------------------------------------------------------------------- #
def kupiec_pof(hits: np.ndarray, p: float) -> tuple[float, float]:
    """Test de couverture non conditionnelle (Kupiec, 1995).

    H0 : la fréquence des exceptions vaut p = 1 - niveau. LR ~ chi2(1).
    """
    hits = np.asarray(hits, dtype=int)
    n, x = len(hits), int(hits.sum())
    pi = x / n
    ll0 = xlogy(n - x, 1 - p) + xlogy(x, p)
    ll1 = xlogy(n - x, 1 - pi) + xlogy(x, pi)
    lr = -2.0 * (ll0 - ll1)
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen_ind(hits: np.ndarray) -> tuple[float, float]:
    """Test d'indépendance des exceptions (Christoffersen, 1998), chaîne de Markov d'ordre 1.

    H0 : P(exception demain | exception aujourd'hui) = P(exception demain | pas d'exception).
    LR ~ chi2(1).
    """
    h = np.asarray(hits, dtype=int)
    prev, nxt = h[:-1], h[1:]
    n00 = int(((prev == 0) & (nxt == 0)).sum())
    n01 = int(((prev == 0) & (nxt == 1)).sum())
    n10 = int(((prev == 1) & (nxt == 0)).sum())
    n11 = int(((prev == 1) & (nxt == 1)).sum())
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll1 = (xlogy(n00, 1 - pi01) + xlogy(n01, pi01)
           + xlogy(n10, 1 - pi11) + xlogy(n11, pi11))
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return float(lr), float(stats.chi2.sf(lr, 1))


def conditional_coverage(hits: np.ndarray, p: float) -> tuple[float, float]:
    """Couverture conditionnelle : LR_cc = LR_uc + LR_ind ~ chi2(2)."""
    lr = kupiec_pof(hits, p)[0] + christoffersen_ind(hits)[0]
    return float(lr), float(stats.chi2.sf(lr, 2))


def basel_zone(n_exceptions: int) -> str:
    """Feux tricolores de Bâle (VaR 99 %, 250 observations)."""
    if n_exceptions <= 4:
        return "vert"
    if n_exceptions <= 9:
        return "orange"
    return "rouge"


# --------------------------------------------------------------------------- #
# Test sur l'Expected Shortfall
# --------------------------------------------------------------------------- #
def acerbi_szekely_z2(losses, var, es, level: float) -> float:
    """Statistique Z2 d'Acerbi et Székely (2014), pertes positives.

    Z2 = 1 - sum(L_t * 1{L_t > VaR_t} / ES_t) / (T * (1 - niveau)).
    Espérance nulle si l'ES est correcte ; Z2 < 0 => ES sous-estimée.
    Seuils indicatifs à 97,5 % : -0,70 (5 %) et -1,80 (0,01 %).
    """
    losses, var, es = map(np.asarray, (losses, var, es))
    hits = losses > var
    return float(1.0 - np.sum(losses * hits / es) / (len(losses) * (1.0 - level)))


Z2_THRESHOLDS = (-0.70, -1.80)


# --------------------------------------------------------------------------- #
# Tableaux de synthèse
# --------------------------------------------------------------------------- #
def var_backtest_table(fc: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    rows = []
    for (m, a), g in fc.groupby(["modele", "niveau"], sort=False):
        hits = (g["perte"] > g["var"]).to_numpy()
        p = 1 - a
        lr_uc, p_uc = kupiec_pof(hits, p)
        lr_ind, p_ind = christoffersen_ind(hits)
        lr_cc, p_cc = conditional_coverage(hits, p)
        rows.append({
            "modele": m, "niveau": a, "n": len(hits), "exceptions": int(hits.sum()),
            "attendues": len(hits) * p, "taux": hits.mean(),
            "LR_uc": lr_uc, "p_uc": p_uc, "LR_ind": lr_ind, "p_ind": p_ind,
            "LR_cc": lr_cc, "p_cc": p_cc,
            # accepté : les trois tests passent ; partiel : couverture conditionnelle acceptée
            # mais un sous-test rejeté ; rejeté : couverture conditionnelle rejetée
            "verdict": ("accepté" if min(p_uc, p_ind, p_cc) > alpha
                        else "partiel" if p_cc > alpha else "rejeté"),
        })
    return pd.DataFrame(rows)


def es_backtest_table(fc: pd.DataFrame, level: float = 0.975) -> pd.DataFrame:
    rows = []
    for m, g in fc[fc["niveau"] == level].groupby("modele", sort=False):
        z2 = acerbi_szekely_z2(g["perte"], g["var"], g["es"], level)
        hits = g["perte"] > g["var"]
        zone = "vert" if z2 > Z2_THRESHOLDS[0] else ("orange" if z2 > Z2_THRESHOLDS[1] else "rouge")
        rows.append({"modele": m, "Z2": z2, "zone": zone,
                     "ES_moyenne": g["es"].mean(),
                     "perte_moy_au_dela_VaR": g.loc[hits, "perte"].mean()})
    return pd.DataFrame(rows)


def rolling_basel_zones(fc: pd.DataFrame, level: float = 0.99, n: int = 250) -> pd.DataFrame:
    """Nombre d'exceptions sur 250 jours glissants pour chaque modèle (VaR 99 %)."""
    g = fc[fc["niveau"] == level].copy()
    g["hit"] = (g["perte"] > g["var"]).astype(int)
    wide = g.pivot(index="date", columns="modele", values="hit")
    return wide.rolling(n).sum().dropna()
