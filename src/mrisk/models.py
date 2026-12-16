"""Modèles de VaR et d'Expected Shortfall sur un horizon d'un jour.

Conventions
-----------
- `R` : matrice (n_jours x n_actifs) des rendements simples de la fenêtre d'estimation.
- `w` : vecteur des poids du portefeuille (rebalancé quotidiennement à poids constants).
- Les pertes sont positives : L = -(R @ w). VaR et ES sont renvoyées en fraction
  de la valeur du portefeuille (multiplier par la valeur pour obtenir des dollars).
- Chaque modèle renvoie {niveau: (VaR, ES)}.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _empirical_var_es(losses: np.ndarray, level: float) -> tuple[float, float]:
    var = float(np.quantile(losses, level))
    es = float(losses[losses >= var].mean())
    return var, es


def _normal_var_es(mu: float, sigma: float, level: float) -> tuple[float, float]:
    """VaR et ES fermées d'une loi normale de la perte, L ~ N(-mu, sigma²)."""
    z = stats.norm.ppf(level)
    var = -mu + z * sigma
    es = -mu + sigma * stats.norm.pdf(z) / (1.0 - level)
    return float(var), float(es)


# --------------------------------------------------------------------------- #
# Estimateurs de covariance / volatilité
# --------------------------------------------------------------------------- #
def ewma_cov(R: np.ndarray, lam: float = 0.94, init: int = 30) -> np.ndarray:
    """Covariance EWMA (RiskMetrics) prévue pour le jour suivant la fenêtre.

    S_{t+1} = lam * S_t + (1 - lam) * r_t r_t'   (moyenne supposée nulle)
    """
    S = np.atleast_2d(np.cov(R[:init].T, ddof=0)) + np.outer(R[:init].mean(0), R[:init].mean(0))
    for r in R[init:]:
        S = lam * S + (1.0 - lam) * np.outer(r, r)
    return S


def ewma_vol_path(x: np.ndarray, lam: float = 0.94, init: int = 30) -> tuple[np.ndarray, float]:
    """Volatilités EWMA ex ante d'une série univariée.

    Renvoie (sigma_t pour chaque observation, calculée avec l'information
    jusqu'en t-1) et la prévision pour le jour suivant la série.
    """
    var = float(np.mean(x[:init] ** 2))
    sig = np.empty_like(x)
    for t, xt in enumerate(x):
        sig[t] = np.sqrt(var)
        var = lam * var + (1.0 - lam) * xt**2
    return sig, float(np.sqrt(var))


# --------------------------------------------------------------------------- #
# Modèles
# --------------------------------------------------------------------------- #
def historical(R, w, levels, **_):
    """Simulation historique : quantile empirique des pertes de la fenêtre."""
    losses = -(R @ w)
    return {a: _empirical_var_es(losses, a) for a in levels}


def parametric_normal(R, w, levels, **_):
    """Variance-covariance : rendement du portefeuille supposé normal (moments de la fenêtre)."""
    mu = float(R.mean(0) @ w)
    sigma = float(np.sqrt(w @ np.atleast_2d(np.cov(R.T, ddof=1)) @ w))
    return {a: _normal_var_es(mu, sigma, a) for a in levels}


def parametric_ewma(R, w, levels, lam: float = 0.94, **_):
    """Variance-covariance avec covariance EWMA (RiskMetrics), moyenne nulle."""
    sigma = float(np.sqrt(w @ ewma_cov(R, lam) @ w))
    return {a: _normal_var_es(0.0, sigma, a) for a in levels}


def monte_carlo_normal(R, w, levels, n_sims: int = 10_000, rng=None, **_):
    """Monte-Carlo : tirages d'une normale multivariée (décomposition de Cholesky)."""
    rng = np.random.default_rng() if rng is None else rng
    mu, cov = R.mean(0), np.atleast_2d(np.cov(R.T, ddof=1))
    L = np.linalg.cholesky(cov)
    sims = mu + rng.standard_normal((n_sims, R.shape[1])) @ L.T
    losses = -(sims @ w)
    return {a: _empirical_var_es(losses, a) for a in levels}


def student_dof(x: np.ndarray, lo: float = 3.0, hi: float = 30.0) -> float:
    """Degrés de liberté par la méthode des moments : kurtosis en excès = 6 / (nu - 4)."""
    k = stats.kurtosis(x, fisher=True, bias=False)
    return float(np.clip(4.0 + 6.0 / k, lo, hi)) if k > 0 else hi


def monte_carlo_t(R, w, levels, n_sims: int = 10_000, rng=None, **_):
    """Monte-Carlo : Student-t multivariée (queues épaisses), même covariance que la fenêtre.

    X = mu + sqrt((nu-2)/W) * L Z  avec W ~ chi2(nu), ce qui donne Cov(X) = Sigma.
    nu est calibré sur la kurtosis du rendement du portefeuille.
    """
    rng = np.random.default_rng() if rng is None else rng
    nu = student_dof(R @ w)
    mu, cov = R.mean(0), np.atleast_2d(np.cov(R.T, ddof=1))
    L = np.linalg.cholesky(cov)
    Z = rng.standard_normal((n_sims, R.shape[1])) @ L.T
    W = rng.chisquare(nu, size=(n_sims, 1))
    sims = mu + Z * np.sqrt((nu - 2.0) / W)
    losses = -(sims @ w)
    return {a: _empirical_var_es(losses, a) for a in levels}


def filtered_historical(R, w, levels, lam: float = 0.94, **_):
    """Simulation historique filtrée (Barone-Adesi, Hull-White).

    Les rendements du portefeuille sont dévolatilisés par leur vol EWMA ex ante,
    puis revolatilisés par la vol prévue pour demain : on garde la forme empirique
    des queues tout en réagissant au régime de volatilité courant.
    """
    x = R @ w
    sig, sig_next = ewma_vol_path(x, lam)
    losses = -(x / sig) * sig_next
    return {a: _empirical_var_es(losses, a) for a in levels}


MODEL_FUNCS = {
    "hist": historical,
    "norm": parametric_normal,
    "ewma": parametric_ewma,
    "mc_norm": monte_carlo_normal,
    "mc_t": monte_carlo_t,
    "fhs": filtered_historical,
}
