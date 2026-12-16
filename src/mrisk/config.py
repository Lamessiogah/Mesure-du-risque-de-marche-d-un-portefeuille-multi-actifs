"""Paramètres de l'étude (un seul endroit à modifier)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
TABLES_DIR = ROOT / "report" / "tables"

# Univers : 5 ETF cotés à New York (même calendrier, cours ajustés des dividendes)
ASSETS = {
    "SPY": "Actions US (S&P 500)",
    "EZU": "Actions zone euro (MSCI EMU)",
    "IEF": "Obligations d'État US 7-10 ans",
    "BNO": "Pétrole Brent",
    "GLD": "Or",
}
WEIGHTS = {"SPY": 0.30, "EZU": 0.20, "IEF": 0.30, "BNO": 0.10, "GLD": 0.10}

START, END = "2016-01-01", "2025-12-31"
PORTFOLIO_VALUE = 1_000_000.0          # en USD
WINDOW = 500                           # fenêtre d'estimation glissante (≈ 2 ans de bourse)
LEVELS = (0.95, 0.975, 0.99)           # 97,5 % : niveau de l'ES réglementaire (FRTB)
EWMA_LAMBDA = 0.94                     # RiskMetrics, données journalières
N_SIMS = 10_000                        # tirages Monte-Carlo par jour
SEED = 42

MODELS = {
    "hist": "Historique",
    "norm": "Paramétrique normale",
    "ewma": "Paramétrique EWMA",
    "mc_norm": "Monte-Carlo normal",
    "mc_t": "Monte-Carlo Student-t",
    "fhs": "Historique filtrée (FHS)",
}

# Épisodes de stress rejoués sur le portefeuille actuel
STRESS_EPISODES = {
    "Krach Covid-19": ("2020-02-19", "2020-03-23"),
    "Choc de taux 2022": ("2022-01-03", "2022-10-14"),
    "Volmageddon 2018": ("2018-01-26", "2018-02-08"),
    "Droits de douane 2025": ("2025-04-02", "2025-04-08"),
}
