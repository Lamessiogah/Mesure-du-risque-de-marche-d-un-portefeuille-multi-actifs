"""Collecte, nettoyage et mise en cohérence des séries de prix."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def download_prices(tickers, start: str, end: str) -> pd.DataFrame:
    """Télécharge les cours de clôture ajustés (dividendes et splits) depuis Yahoo Finance."""
    import yfinance as yf

    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(list(tickers), start=start, end=end_excl, auto_adjust=True, progress=False)
    px = raw["Close"][list(tickers)]
    px.index = pd.to_datetime(px.index).tz_localize(None)
    px.index.name = "date"
    return px


def load_prices(path: Path, tickers, start: str, end: str, refresh: bool = False) -> pd.DataFrame:
    """Lit le cache CSV s'il existe, sinon télécharge puis met en cache."""
    path = Path(path)
    if path.exists() and not refresh:
        px = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        px = download_prices(tickers, start, end)
        path.parent.mkdir(parents=True, exist_ok=True)
        px.to_csv(path, float_format="%.6f")
    return px.loc[start:end, list(tickers)]


def clean_prices(px: pd.DataFrame, max_ffill: int = 3) -> tuple[pd.DataFrame, dict]:
    """Nettoie les prix et renvoie un rapport de qualité des données.

    - tri chronologique et suppression des dates dupliquées ;
    - suppression des prix nuls / négatifs (valeurs aberrantes de flux) ;
    - report de la dernière valeur connue sur au plus `max_ffill` séances ;
    - conservation des seules dates où les 5 actifs ont un prix (alignement).
    """
    report = {"lignes_brutes": len(px)}
    px = px.sort_index()
    dup = px.index.duplicated(keep="last")
    report["dates_dupliquees"] = int(dup.sum())
    px = px[~dup]
    bad = px <= 0
    report["prix_non_positifs"] = int(bad.sum().sum())
    px = px.mask(bad)
    report["valeurs_manquantes"] = int(px.isna().sum().sum())
    filled = px.ffill(limit=max_ffill)
    report["valeurs_reportees"] = int(px.isna().sum().sum() - filled.isna().sum().sum())
    px = filled.dropna(how="any")
    report["lignes_finales"] = len(px)
    report["debut"], report["fin"] = px.index[0].date(), px.index[-1].date()
    return px, report


def compute_returns(px: pd.DataFrame, kind: str = "simple") -> pd.DataFrame:
    """Rendements journaliers simples (agrégeables entre actifs) ou logarithmiques."""
    if kind == "simple":
        r = px.pct_change()
    elif kind == "log":
        r = np.log(px).diff()
    else:
        raise ValueError(kind)
    return r.dropna(how="any")


def flag_outliers(returns: pd.DataFrame, k: float = 8.0) -> pd.DataFrame:
    """Repère les rendements extrêmes par z-score robuste (médiane / MAD).

    Ils sont signalés, pas supprimés : ce sont des événements de marché réels
    (mars 2020...) qui doivent rester dans un calcul de risque.
    """
    med = returns.median()
    mad = (returns - med).abs().median() * 1.4826
    z = (returns - med) / mad
    out = z.abs().stack()
    out = out[out > k].rename("z_robuste").reset_index()
    out.columns = ["date", "actif", "z_robuste"]
    out["rendement"] = [returns.at[d, a] for d, a in zip(out["date"], out["actif"])]
    return out.sort_values("date").reset_index(drop=True)
