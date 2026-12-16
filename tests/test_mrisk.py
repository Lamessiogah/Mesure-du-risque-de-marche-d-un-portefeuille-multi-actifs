"""Tests unitaires : formules fermées, propriétés statistiques et cas limites."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mrisk import backtest as B, models as M  # noqa: E402


@pytest.fixture
def gaussian_window():
    rng = np.random.default_rng(0)
    cov = np.array([[1.0, 0.3], [0.3, 0.5]]) * 1e-4
    R = rng.multivariate_normal([0.0, 0.0], cov, size=200_000)
    return R, np.array([0.6, 0.4]), cov


def test_normal_var_es_closed_form():
    var, es = M._normal_var_es(0.0, 0.01, 0.99)
    assert var == pytest.approx(2.326348 * 0.01, rel=1e-6)
    assert es == pytest.approx(0.01 * stats.norm.pdf(2.326348) / 0.01, rel=1e-5)
    assert es > var


def test_models_agree_on_gaussian_data(gaussian_window):
    """Sur des données normales, toutes les méthodes doivent converger vers la même VaR."""
    R, w, cov = gaussian_window
    true = stats.norm.ppf(0.99) * np.sqrt(w @ cov @ w)
    rng = np.random.default_rng(1)
    for f in (M.historical, M.parametric_normal, M.monte_carlo_normal):
        v = f(R, w, [0.99], n_sims=200_000, rng=rng)[0.99][0]
        assert v == pytest.approx(true, rel=0.03), f.__name__


def test_student_t_fatter_tails_than_normal(gaussian_window):
    R, w, _ = gaussian_window
    rng = np.random.default_rng(2)
    heavy = R * np.sqrt(3 / rng.chisquare(5, size=(len(R), 1)))  # t(5), kurtosis 6
    t_es = M.monte_carlo_t(heavy, w, [0.99], n_sims=100_000, rng=rng)[0.99][1]
    n_es = M.monte_carlo_normal(heavy, w, [0.99], n_sims=100_000, rng=rng)[0.99][1]
    assert t_es > n_es
    assert 4.0 < M.student_dof(heavy @ w) < 7.5


def test_ewma_reacts_to_volatility_shock():
    rng = np.random.default_rng(3)
    R = np.vstack([rng.normal(0, 0.005, (480, 1)), rng.normal(0, 0.03, (20, 1))])
    w = np.array([1.0])
    assert M.parametric_ewma(R, w, [0.99])[0.99][0] > 2 * M.parametric_normal(R, w, [0.99])[0.99][0]
    assert M.filtered_historical(R, w, [0.99])[0.99][0] > 2 * M.historical(R, w, [0.99])[0.99][0]


def test_kupiec_zero_when_rate_matches():
    hits = np.zeros(1000, dtype=int)
    hits[::100] = 1  # 10 exceptions sur 1000 = 1 %
    lr, p = B.kupiec_pof(hits, 0.01)
    assert lr == pytest.approx(0.0, abs=1e-10) and p == pytest.approx(1.0)


def test_kupiec_known_value():
    hits = np.r_[np.ones(20), np.zeros(980)]  # 2 % au lieu de 1 %
    lr, _ = B.kupiec_pof(hits, 0.01)
    x, n = 20, 1000
    expected = -2 * ((n - x) * np.log(0.99) + x * np.log(0.01)
                     - (n - x) * np.log(0.98) - x * np.log(0.02))
    assert lr == pytest.approx(expected)


def test_kupiec_no_exception_edge_case():
    lr, p = B.kupiec_pof(np.zeros(250), 0.01)
    assert np.isfinite(lr) and lr == pytest.approx(-2 * 250 * np.log(0.99))


def test_christoffersen_detects_clustering():
    spread = np.zeros(1000, dtype=int); spread[::100] = 1
    cluster = np.zeros(1000, dtype=int); cluster[500:510] = 1
    assert B.christoffersen_ind(spread)[1] > 0.5
    assert B.christoffersen_ind(cluster)[1] < 0.001
    assert B.conditional_coverage(cluster, 0.01)[1] < 0.001


def test_basel_zones():
    assert [B.basel_zone(k) for k in (0, 4, 5, 9, 10)] == ["vert", "vert", "orange", "orange", "rouge"]


def test_z2_centred_under_correct_model():
    rng = np.random.default_rng(4)
    L = rng.standard_normal(200_000)
    var, es = M._normal_var_es(0.0, 1.0, 0.975)
    z_ok = B.acerbi_szekely_z2(L, np.full_like(L, var), np.full_like(L, es), 0.975)
    z_bad = B.acerbi_szekely_z2(1.5 * L, np.full_like(L, var), np.full_like(L, es), 0.975)
    assert abs(z_ok) < 0.05 and z_bad < B.Z2_THRESHOLDS[1]


def test_rolling_forecast_has_no_lookahead():
    """Changer le rendement du jour t ne doit pas modifier la prévision du jour t."""
    import pandas as pd
    rng = np.random.default_rng(5)
    df = pd.DataFrame(rng.normal(0, 0.01, (60, 2)), index=pd.bdate_range("2020-01-01", periods=60))
    w = np.array([0.5, 0.5])
    a = B.rolling_forecasts(df, w, 50, [0.99], models=["hist", "norm", "ewma", "fhs"])
    df2 = df.copy(); df2.iloc[55] = -0.5
    b = B.rolling_forecasts(df2, w, 50, [0.99], models=["hist", "norm", "ewma", "fhs"])
    d = df.index[55]
    assert np.allclose(a[a.date == d]["var"], b[b.date == d]["var"])
    assert not np.allclose(a[a.date == df.index[56]]["var"], b[b.date == df.index[56]]["var"])
