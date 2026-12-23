
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from beyondalgo.config import PROJECT_ROOT
from beyondalgo.stats.inference import holm, wilcoxon_paired
from beyondalgo.strategies import get_strategy
from beyondalgo.strategies.benchmarks import ADJUSTED

RULES = {"bollingerx": "bollinger", "macdx": "macd", "emax": "ema"}
SNAME = {"bollinger": "Bollinger MR", "macd": "MACD", "ema": "EMA cross"}
MS = {"bollinger": "Boll", "macd": "Macd", "ema": "Ema"}
OPT = {"random": ("RS", "Rs"), "bayes": ("TPE", "Tpe"), "cmaes": ("CMA-ES", "Cma")}
SEEDS = range(10)


def load(run: Path, name: str, rules: list[str]) -> pd.DataFrame:
    out = []
    for d in sorted((run / "experiments").iterdir()):
        s, a = d.name.split("_", 1)
        if s in rules:
            out.append(pd.read_parquet(d / f"{name}.parquet").assign(strategy=s, asset=a))
    return pd.concat(out, ignore_index=True)


def pair(m: pd.DataFrame, budget: int | None = 100) -> pd.DataFrame:
    if budget is not None:
        m = m[(m.budget == budget) | (m.budget == 0)]
    m = m[(m.seed < 0) | m.seed.isin(SEEDS)]
    return m.groupby(["strategy", "asset", "method"]).sharpe.mean().unstack("method")


def fmt_p(p: float) -> str:
    return "1.000" if p >= 0.9995 else f"{p:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", default="paper_final")
    ap.add_argument("--expanded", default="results/runs/20261124T145334Z_64e59302")
    ap.add_argument("--hourly", default="results/runs/20261103T120734Z_3d181adf")
    ap.add_argument("--bench", default="results/runs/20261103T175705Z_2548731d")
    a = ap.parse_args()
    paper = PROJECT_ROOT / a.paper_dir
    out = PROJECT_ROOT / "results/analysis/expanded"
    out.mkdir(parents=True, exist_ok=True)
    E, H, B = (PROJECT_ROOT / x for x in (a.expanded, a.hourly, a.bench))
    orig = list(RULES.values())

    mE = load(E, "oos_metrics", list(RULES))
    mE["strategy"] = mE.strategy.map(RULES)
    mH = load(H, "oos_metrics", orig)
    mB = load(B, "oos_metrics", orig)
    pE = pair(mE).add_suffix("_x")
    pO = pd.concat([pair(mH)[["random", "bayes", "baseline"]], pair(mB)[["cmaes", "adjusted"]]], axis=1)
    P = pd.concat([pO, pE], axis=1)
    assert P.notna().all().all() and len(P) == 36, P.isna().sum()
    P.to_csv(out / "pairs_sharpe.csv")

    fams = {"X1": [], "X2": []}
    for s in orig:
        g = P.loc[s]
        for m in OPT:
            fams["X1"].append({"strategy": s, "method": m, **wilcoxon_paired(g[f"{m}_x"].to_numpy(), g[m].to_numpy())})
            fams["X2"].append({"strategy": s, "method": m,
                               **wilcoxon_paired(g[f"{m}_x"].to_numpy(), g["adjusted"].to_numpy())})
    T = {}
    for k, rows in fams.items():
        t = pd.DataFrame(rows)
        t["p_holm"] = holm(t.p_value.tolist())
        t.to_csv(out / f"family_{k}.csv", index=False)
        T[k] = t.set_index(["strategy", "method"])

    sE = load(E, "selections", list(RULES))
    sE["strategy"] = sE.strategy.map(RULES)
    sE = sE[sE.seed.isin(SEEDS)]
    sH = load(H, "selections", orig)
    sH = sH[sH.seed.isin(SEEDS) & sH.method.isin(["random", "bayes"])]
    sB = load(B, "selections", orig)
    sB = sB[sB.seed.isin(SEEDS) & (sB.method == "cmaes")]
    sO = pd.concat([sH, sB], ignore_index=True)

    def outside(df: pd.DataFrame, s: str) -> pd.Series:
        flag = pd.Series(False, index=df.index)
        for p in get_strategy(s).space:
            v = df[f"p_{p.name}"]
            flag |= (v > p.high) | (v < p.low)
        return flag

    def near_adjusted(df: pd.DataFrame, s: str) -> pd.Series:
        adj = ADJUSTED[s].baseline
        ok = pd.Series(True, index=df.index)
        for k, v in adj.items():
            if k in ("k", "threshold"):
                continue
            col = df[f"p_{k}"].astype(float)
            if s in ("macd", "ema") and k in ("fast", "slow"):
                lo = np.minimum(df["p_fast"], df["p_slow"]).astype(float)
                hi = np.maximum(df["p_fast"], df["p_slow"]).astype(float)
                col = lo if k == "fast" else hi
            ok &= (col >= v / 2) & (col <= v * 2)
        return ok

    rows, macros = [], {}
    gapdf = []
    for s in orig:
        for m, (lab, mm) in OPT.items():
            for space, S, M in (("x", sE, mE), ("o", sO, pd.concat([mH, mB]))):
                sel = S[(S.strategy == s) & (S.method == m) & (S.budget == 100)]
                met = M[(M.strategy == s) & (M.method == m) & (M.budget == 100) & M.seed.isin(SEEDS)]
                r = {"strategy": s, "method": m, "space": space,
                     "outside_pct": 100 * outside(sel, s).mean(),
                     "near_adjusted_pct": 100 * near_adjusted(sel, s).mean(),
                     "is_sharpe": sel.is_sharpe.mean(), "fold_oos_sharpe": sel.oos_sharpe.mean(),
                     "turnover": met.turnover_per_year.mean(),
                     **{f"median_{c[2:]}": sel[c].median() for c in sel.columns if c.startswith("p_") and sel[c].notna().any()}}
                r["gap"] = r["is_sharpe"] - r["fold_oos_sharpe"]
                for b in (25, 50, 100):
                    mb = M[(M.strategy == s) & (M.method == m) & (M.budget == b) & M.seed.isin(SEEDS)]
                    r[f"oos_b{b}"] = mb.groupby("asset").sharpe.mean().mean()
                rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(out / "descriptives.csv", index=False)
    turnover_adj = mB[(mB.method == "adjusted") & mB.strategy.isin(orig)].groupby("strategy").turnover_per_year.mean()

    lines = []
    for s in orig:
        g = P.loc[s]
        cells = [SNAME[s], f"{g['adjusted'].mean():.2f}"]
        macros[f"Xp{MS[s]}Adj"] = f"{g['adjusted'].mean():.2f}"
        for m, (lab, mm) in OPT.items():
            cells += [f"{g[m].mean():.2f}", f"{g[m + '_x'].mean():.2f}"]
            macros[f"Xp{MS[s]}{mm}Orig"] = f"{g[m].mean():.2f}"
            macros[f"Xp{MS[s]}{mm}Exp"] = f"{g[m + '_x'].mean():.2f}"
        lines.append(" & ".join(cells) + r" \\")
        closed = np.mean([(g[m + "_x"].mean() - g[m].mean()) / (g["adjusted"].mean() - g[m].mean()) for m in OPT])
        macros[f"Xp{MS[s]}GapClosed"] = f"{100 * closed:.0f}"
    (paper / "tables/xp_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tl = []
    for s in orig:
        cells = [SNAME[s]]
        for k in ("X1", "X2"):
            for m, (lab, mm) in OPT.items():
                t = T[k].loc[(s, m)]
                cells.append(f"{t.median_diff:+.2f} ({fmt_p(t.p_holm)})".replace("-0.00", "0.00").replace("+0.00", "0.00"))
                kk = {"X1": "XOne", "X2": "XTwo"}[k]
                macros[f"Xp{MS[s]}{mm}{kk}Md"] = f"{t.median_diff:+.2f}"
                macros[f"Xp{MS[s]}{mm}{kk}P"] = fmt_p(t.p_holm)
                macros[f"Xp{MS[s]}{mm}{kk}Npos"] = str(int(t.n_positive))
                other = P.loc[s][m] if k == "X1" else P.loc[s]["adjusted"]
                macros[f"Xp{MS[s]}{mm}{kk}Nneg"] = str(int((P.loc[s][m + "_x"] < other).sum()))
        tl.append(" & ".join(cells) + r" \\")
    (paper / "tables/xp_tests.tex").write_text("\n".join(tl) + "\n", encoding="utf-8")

    dl = []
    for s in orig:
        first = True
        for m, (lab, mm) in OPT.items():
            for space in ("o", "x"):
                r = D[(D.strategy == s) & (D.method == m) & (D.space == space)].iloc[0]
                pars = ", ".join(f"{r[c]:.0f}" if c != "median_k" else f"{r[c]:.1f}"
                                 for c in D.columns if c.startswith("median_") and pd.notna(r[c]))
                dl.append(f"{SNAME[s] if first else ''} & {lab} & {'expanded' if space == 'x' else 'original'} & "
                          f"{pars} & {r.outside_pct:.0f} & {r.near_adjusted_pct:.0f} & {r.turnover:.0f} & "
                          f"{r.is_sharpe:.2f} & {r.gap:.2f} & {r.oos_b25:.2f} & {r.oos_b50:.2f} & {r.oos_b100:.2f} \\\\")
                first = False
                if space == "x":
                    macros[f"Xp{MS[s]}{mm}Outside"] = f"{r.outside_pct:.0f}"
                    macros[f"Xp{MS[s]}{mm}Near"] = f"{r.near_adjusted_pct:.0f}"
                    macros[f"Xp{MS[s]}{mm}Turn"] = f"{r.turnover:.0f}"
                    macros[f"Xp{MS[s]}{mm}Gap"] = f"{r.gap:.2f}"
                    macros[f"Xp{MS[s]}{mm}Is"] = f"{r.is_sharpe:.2f}"
                else:
                    macros[f"Xp{MS[s]}{mm}GapOrig"] = f"{r.gap:.2f}"
                    macros[f"Xp{MS[s]}{mm}IsOrig"] = f"{r.is_sharpe:.2f}"
                    macros[f"Xp{MS[s]}{mm}TurnOrig"] = f"{r.turnover:.0f}"
        macros[f"Xp{MS[s]}AdjTurn"] = f"{turnover_adj[s]:.0f}"
    (paper / "tables/xp_descriptives.tex").write_text("\n".join(dl) + "\n", encoding="utf-8")

    n_sig_worse = int(((T["X2"].p_holm < 0.05) & (T["X2"].median_diff < 0)).sum())
    n_sig_better_x1 = int(((T["X1"].p_holm < 0.05) & (T["X1"].median_diff > 0)).sum())
    n_sig_worse_x1 = int(((T["X1"].p_holm < 0.05) & (T["X1"].median_diff < 0)).sum())
    macros.update({"XpNSigWorseAdj": str(n_sig_worse), "XpNSigBetterOrig": str(n_sig_better_x1),
                   "XpNSigWorseOrig": str(n_sig_worse_x1)})

    an = PROJECT_ROOT / "results/analysis" / E.name
    v = json.loads((an / "audit_verification.json").read_text())
    r = json.loads((an / "reconciliation.json").read_text())
    macros.update({"XpRootsVerified": str(v["n_verified"]), "XpRootsTotal": str(v["n_anchored_units"]),
                   "XpLeaves": f"{v['n_leaves']:,}", "XpPlanned": str(r["planned"]),
                   "XpCompleted": str(r["completed"]), "XpMissing": str(r["missing_tasks_total"]),
                   "XpUnexpected": str(r["unexpected_tasks_total"])})
    assert r["plan_source"] == "anchored before execution" and r["all_anchored_after_plan"]
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from verify_implementation import check_returns 
    cr = check_returns(E.name)
    macros.update({"XpEqRuns": f"{cr['runs']:,}", "XpEqMaxErr": ("0" if cr['max_sharpe_err'] == 0 else f"{cr['max_sharpe_err']:.0e}"),
                   "XpTrades": f"{cr['trades']:,}"})
    print("Eq.(1) check:", {k: cr[k] for k in ("runs", "max_sharpe_err", "max_daily_err", "cost_mismatch",
                                                "trades", "max_trade_err")})
    (paper / "numbers_xp.tex").write_text(
        "% generated by scripts/expanded_analysis.py -- do not edit\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())), encoding="utf-8")
    (out / "macros.json").write_text(json.dumps(macros, indent=1), encoding="utf-8")
    print(P.groupby(level=0).mean().round(3).to_string())
    for k in T:
        print(k)
        print(T[k][["median_diff", "n_positive", "rank_biserial", "p_holm"]].round(3).to_string())
    print(D.round(2).to_string())


if __name__ == "__main__":
    main()
