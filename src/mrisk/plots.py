"""Graphiques (PNG haute résolution, utilisés par le README et le rapport PDF)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from scipy import stats

# Palette catégorielle validée (ordre fixe, jamais recyclée)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
EXC = "#ec4647"  # exceptions
ZONES = {"vert": "#3aa655", "orange": "#f2a600", "rouge": "#d6383a"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.6, "text.color": INK,
})


def _save(fig, path):
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _pct(ax, axis="y", dec=0):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=dec)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def _kusd(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1e3:,.0f} k$"))


def prices_base100(px: pd.DataFrame, labels: dict, path):
    base = px / px.iloc[0] * 100
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, c in enumerate(base):
        ax.plot(base.index, base[c], color=PALETTE[i], lw=1.4)
    # étiquettes directes en fin de courbe, écartées pour éviter les collisions
    ends = base.iloc[-1].sort_values()
    ypos, last = {}, -1e9
    for c, v in ends.items():
        y = max(v, last + 18)
        ypos[c], last = y, y
    for i, c in enumerate(base):
        ax.annotate(f"{labels[c]} ({c}) {base[c].iloc[-1]:.0f}", (base.index[-1], ypos[c]),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
        ax.plot([base.index[-1]], [base[c].iloc[-1]], "o", ms=4, color=PALETTE[i])
    ax.axhline(100, color=NEUTRAL, lw=0.8)
    ax.set_title("Évolution des cinq actifs (base 100 au 4 janv. 2016, dividendes réinvestis)")
    ax.set_ylabel("Indice")
    ax.margins(x=0.01)
    _save(fig, path)


def distribution(port_ret: pd.Series, path):
    x = port_ret.to_numpy()
    mu, sd = x.mean(), x.std(ddof=1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    bins = np.linspace(x.min(), x.max(), 120)
    a1.hist(x, bins=bins, density=True, color=PALETTE[0], alpha=0.85, edgecolor="white", linewidth=0.3,
            label="Rendements observés")
    g = np.linspace(x.min(), x.max(), 400)
    a1.plot(g, stats.norm.pdf(g, mu, sd), color=PALETTE[1], lw=1.8, label="Loi normale (même μ, σ)")
    a1.set_yscale("log")
    a1.set_ylim(1e-2, None)
    _pct(a1, "x", 0)
    a1.set_title("Distribution des rendements du portefeuille")
    a1.set_ylabel("Densité (échelle log)")
    a1.legend(loc="upper left", fontsize=8)
    k = stats.kurtosis(x)
    a1.text(0.98, 0.95, f"Kurtosis en excès : {k:.1f}\nAsymétrie : {stats.skew(x):.2f}",
            transform=a1.transAxes, ha="right", va="top", fontsize=8.5, color=INK2)
    (osm, osr), (slope, inter, _) = stats.probplot((x - mu) / sd, dist="norm")
    a2.plot(osm, osr, "o", ms=2.5, color=PALETTE[0], alpha=0.7)
    a2.plot(osm, osm, color=PALETTE[1], lw=1.5, label="Référence normale")
    a2.set_title("QQ-plot contre la loi normale")
    a2.set_xlabel("Quantiles théoriques")
    a2.set_ylabel("Quantiles observés (standardisés)")
    a2.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def correlations(returns: pd.DataFrame, path_heat, path_roll, window=126):
    corr = returns.corr()
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns)
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.55 else INK)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Corrélations des rendements (2016-2025)")
    _save(fig, path_heat)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    pairs = [("SPY", "IEF", "Actions US / Obligations US"), ("SPY", "GLD", "Actions US / Or"),
             ("SPY", "BNO", "Actions US / Brent")]
    for i, (a, b, lab) in enumerate(pairs):
        rc = returns[a].rolling(window).corr(returns[b])
        ax.plot(rc.index, rc, color=PALETTE[i], lw=1.4, label=lab)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-1, 1)
    ax.set_title(f"Corrélations glissantes sur {window} jours : la couverture actions/obligations s'inverse en 2022-2023")
    ax.legend(loc="lower left", ncol=3, fontsize=8.5)
    ax.axvspan(pd.Timestamp("2022-01-01"), pd.Timestamp("2023-06-30"), color=GRID, alpha=0.6, lw=0)
    _save(fig, path_roll)


def var_panels(fc: pd.DataFrame, models: dict, value: float, path, level=0.99):
    d = fc[fc["niveau"] == level]
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True, sharey=True)
    for ax, (i, (m, lab)) in zip(axes.flat, enumerate(models.items())):
        g = d[d["modele"] == m].set_index("date")
        pnl = -g["perte"] * value
        ax.bar(g.index, pnl, width=1.0, color=NEUTRAL, linewidth=0)
        ax.plot(g.index, -g["var"] * value, color=PALETTE[i], lw=1.3)
        hits = g["perte"] > g["var"]
        ax.plot(g.index[hits], pnl[hits], "o", ms=4, color=EXC, mec="white", mew=0.6)
        ax.set_title(f"{lab} — {int(hits.sum())} exceptions (attendu {len(g)*(1-level):.0f})", fontsize=9.5)
        _kusd(ax)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle(f"P&L journalier (gris) et VaR {level:.0%} prévue la veille (ligne) — exceptions en rouge",
                 x=0.01, ha="left", fontweight="bold", fontsize=11.5)
    fig.tight_layout()
    _save(fig, path)


def cumulative_exceptions(fc: pd.DataFrame, models: dict, path, level=0.99):
    d = fc[fc["niveau"] == level]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, (m, lab) in enumerate(models.items()):
        g = d[d["modele"] == m].set_index("date")
        c = (g["perte"] > g["var"]).cumsum()
        ax.step(c.index, c, where="post", color=PALETTE[i], lw=1.5, label=f"{lab} ({c.iloc[-1]})")
    n = len(g)
    ax.plot(g.index, np.arange(1, n + 1) * (1 - level), color=INK, lw=1.2, ls="--", label=f"Attendu ({n*(1-level):.0f})")
    ax.set_title(f"Exceptions cumulées de la VaR {level:.0%} : les sauts de mars 2020 trahissent le regroupement")
    ax.set_ylabel("Nombre d'exceptions")
    ax.legend(fontsize=8.5, loc="upper left")
    _save(fig, path)


def basel_heatmap(counts: pd.DataFrame, models: dict, path):
    from .backtest import basel_zone
    z = counts.apply(lambda s: s.map(lambda v: {"vert": 0, "orange": 1, "rouge": 2}[basel_zone(int(v))]))
    z = z[list(models)]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    cmap = ListedColormap([ZONES["vert"], ZONES["orange"], ZONES["rouge"]])
    x = mdates.date2num(z.index.to_pydatetime())
    ax.imshow(z.T.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest",
              extent=[x[0], x[-1], len(models) - 0.5, -0.5])
    ax.set_yticks(range(len(models)), [models[m] for m in z.columns])
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    share = {m: (z[m] == 0).mean() for m in z.columns}
    for i, m in enumerate(z.columns):
        ax.text(x[-1] + 15, i, f"{share[m]:.0%} en vert", va="center", fontsize=8.5, color=INK)
    ax.set_title("Feux tricolores de Bâle (VaR 99 %, exceptions sur 250 jours glissants)")
    handles = [matplotlib.patches.Patch(color=ZONES[k], label=lab) for k, lab in
               [("vert", "Vert (0-4)"), ("orange", "Orange (5-9)"), ("rouge", "Rouge (≥10)")]]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8.5)
    _save(fig, path)


def risk_contributions(contrib: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    idx = np.arange(len(contrib))
    w = 0.27
    series = [("poids", "Poids dans le portefeuille"), ("part_VaR", "Part de la VaR 99 % (normale)"),
              ("part_ES", "Part de l'ES 97,5 % (historique)")]
    for i, (col, lab) in enumerate(series):
        b = ax.bar(idx + (i - 1) * w, contrib[col], width=w - 0.02, color=PALETTE[i], label=lab)
        ax.bar_label(b, labels=[f"{v:.0%}" for v in contrib[col]], fontsize=7.5, padding=2, color=INK2)
    ax.set_xticks(idx, contrib.index)
    _pct(ax)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title("Qui porte le risque ? Poids vs contributions d'Euler (fenêtre au 31/12/2025)")
    ax.legend(fontsize=8.5, loc="upper right")
    _save(fig, path)


def mc_convergence(sizes, estimates, analytic, value, path):
    est = np.asarray(estimates) * value
    mean, lo, hi = est.mean(1), np.percentile(est, 5, 1), np.percentile(est, 95, 1)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.fill_between(sizes, lo, hi, color=PALETTE[0], alpha=0.2, lw=0, label="Intervalle 5 %-95 % (200 répétitions)")
    ax.plot(sizes, mean, color=PALETTE[0], marker="o", ms=4, label="Moyenne des estimations Monte-Carlo")
    ax.axhline(analytic * value, color=PALETTE[1], ls="--", lw=1.4, label="Valeur analytique (normale)")
    ax.set_xscale("log")
    ax.set_xlabel("Nombre de simulations")
    _kusd(ax)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1e3:,.1f} k$"))
    ax.set_title("Convergence de la VaR 99 % Monte-Carlo vers la formule fermée")
    ax.legend(fontsize=8.5)
    _save(fig, path)
