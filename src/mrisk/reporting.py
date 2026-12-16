"""Export des tableaux de résultats au format LaTeX (inclus par report/rapport.tex)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _num(x, d=0):
    s = f"{abs(x):,.{d}f}".replace(",", "\\,").replace(".", "{,}")
    return ("$-$" + s) if round(x, d) < 0 else s


def _pct(x, d=1):
    return _num(100 * x, d) + "\\,\\%"


def _p(x):
    return "$<$0{,}001" if x < 0.001 else _num(x, 3)


def _write(path: Path, header: str, rows: list[str], cols: str):
    body = "\n".join(rows)
    path.write_text(f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n",
                    encoding="utf-8")


def export_tables(out: Path, names: dict, assets: dict, desc, bt, es_bt, zones, latest, contrib, stress):
    out.mkdir(parents=True, exist_ok=True)
    # Statistiques descriptives
    rows = []
    for k, r in desc.iterrows():
        lab = k if k in assets else "\\textbf{Portefeuille}"
        rows.append(f"{lab} & {_pct(r['rendement_annualise'])} & {_pct(r['volatilite_annualisee'])} & "
                    f"{_num(r['asymetrie'], 2)} & {_num(r['kurtosis_excès'], 1)} & {_pct(r['pire_jour'])} & "
                    f"{_pct(r['perte_max_cumulee'])} \\\\")
    _write(out / "stats.tex", "Actif & Rdt ann. & Vol. ann. & Asym. & Kurt. exc. & Pire jour & Perte max.",
           rows, "lrrrrrr")
    # Backtest VaR
    rows = []
    for lvl in (0.95, 0.99):
        rows.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{VaR {_num(100*lvl,0)}\\,\\% -- {_num(bt.loc[bt.niveau==lvl,'attendues'].iloc[0],1)} exceptions attendues}}}} \\\\")
        for _, r in bt[bt.niveau == lvl].iterrows():
            v = "\\textcolor{%s}{%s}" % ({"accepté": "ok", "partiel": "warn", "rejeté": "ko"}[r.verdict], r.verdict)
            rows.append(f"{names[r.modele]} & {r.exceptions} & {_pct(r.taux, 2)} & {_num(r.LR_uc, 2)} & {_p(r.p_uc)} & "
                        f"{_p(r.p_ind)} & {_p(r.p_cc)} & {v} \\\\")
    _write(out / "backtest_var.tex",
           "Modèle & Exc. & Taux & LR$_{uc}$ & $p_{uc}$ & $p_{ind}$ & $p_{cc}$ & Verdict (5\\,\\%)", rows, "lrrrrrrl")
    # Backtest ES + feux de Bâle
    rows = []
    for _, r in es_bt.iterrows():
        z = zones.loc[r.modele]
        col = {"vert": "ok", "orange": "warn", "rouge": "ko"}[r.zone]
        rows.append(f"{names[r.modele]} & {_num(r.Z2, 2)} & \\textcolor{{{col}}}{{{r.zone}}} & {_pct(r.ES_moyenne, 2)} & "
                    f"{_pct(r.perte_moy_au_dela_VaR, 2)} & {_pct(z.get('vert', 0), 0)} & {_pct(z.get('rouge', 0), 0)} \\\\")
    _write(out / "backtest_es.tex",
           "Modèle & $Z_2$ & Zone & ES moy. & Perte moy. $>$ VaR & \\% vert & \\% rouge", rows, "lrlrrrr")
    # VaR au 31/12/2025
    rows = [f"{r.nom} & {_num(r.VaR95)} & {_num(r.VaR99)} & {_num(r.ES975)} & {_num(r.ES99)} \\\\" for _, r in latest.iterrows()]
    _write(out / "var_latest.tex", "Modèle & VaR 95\\,\\% & VaR 99\\,\\% & ES 97{,}5\\,\\% & ES 99\\,\\%", rows, "lrrrr")
    # Contributions
    rows = [f"{k} & {_pct(r.poids, 0)} & {_pct(r.part_VaR)} & {_pct(r.part_ES)} \\\\" for k, r in contrib.iterrows()]
    _write(out / "contrib.tex", "Actif & Poids & Part VaR 99\\,\\% & Part ES 97{,}5\\,\\%", rows, "lrrr")
    # Stress
    rows = [f"{r.episode} & {pd.Timestamp(r.debut):%d/%m/%y}--{pd.Timestamp(r.fin):%d/%m/%y} & {_pct(r.perf_portefeuille)} & {_num(r.perte_USD)} & "
            f"{_pct(r.pire_jour)} & {_pct(r.perf_SPY)} & {_pct(r.perf_IEF)} & {_pct(r.perf_BNO)} \\\\" for _, r in stress.iterrows()]
    _write(out / "stress.tex", "Épisode & Période & Portef. & Perte (\\$) & Pire jour & SPY & IEF & BNO", rows, "llrrrrrr")
