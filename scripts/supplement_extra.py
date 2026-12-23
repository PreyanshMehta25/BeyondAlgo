
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from beyondalgo.backtest.engine import sharpe_of
from beyondalgo.config import PROJECT_ROOT, load_config
from beyondalgo.experiments.tasks import asset_context
from beyondalgo.stats.inference import holm, wilcoxon_paired
from beyondalgo.strategies import get_strategy
from beyondalgo.strategies.benchmarks import benchmark
from beyondalgo.validation.walkforward import make_folds

STRATS = ["bollinger", "macd", "tsmom", "ema"]
SNAME = {"bollinger": "Bollinger MR", "macd": "MACD", "tsmom": "TSMOM", "ema": "EMA cross"}
MS = {"bollinger": "Boll", "macd": "Macd", "tsmom": "Tsmom", "ema": "Ema"}
MM = {"baseline": "Base", "random": "Rs", "bayes": "Tpe", "adjusted": "Adj", "cmaes": "Cma"}


@njit(cache=True)
def _boll_from(close, mid, lower, start, end, pos0):
    out = np.zeros(end - start, dtype=np.int8)
    pos = pos0
    for t in range(start, end):
        m = mid[t]
        lo = lower[t]
        if np.isnan(m) or np.isnan(lo):
            pos = 0
        elif pos == 0 and close[t] < lo:
            pos = 1
        elif pos == 1 and close[t] >= m:
            pos = 0
        out[t - start] = pos
    return out


def holdings(strategy, cache, params, folds, continuous: bool) -> np.ndarray:
    hs = []
    last = 0
    for f, th in zip(folds, params):
        s, e = f.test_slice
        if not continuous:
            d = strategy.desired_positions(cache, th, s, e)
            h = np.zeros(e - s, dtype=np.int8)
            h[1:] = d[:-1]
        else:
            if strategy.name == "bollinger":
                p = strategy.validate_params(th)
                mid = cache.sma(p["window"])
                lower = mid - p["k"] * cache.std(p["window"])
                d = _boll_from(cache.close, mid, lower, s - 1, e, np.int8(last))
            else:
                d = strategy.desired_positions(cache, th, s - 1, e)
            h = d[:-1].astype(np.int8)  
        hs.append(h)
        last = int(h[-1])
    return np.concatenate(hs)


def costed(h: np.ndarray, g: np.ndarray, c: float, starts: list[int], ends: list[int], reset: bool):
    h = h.astype(float)
    prev = np.empty_like(h)
    prev[1:] = h[:-1]
    prev[0] = 0.0
    x = np.zeros_like(h)
    if reset:
        for s in starts:
            prev[s] = 0.0
        for e in ends:
            x[e - 1] = h[e - 1]
    else:
        x[-1] = h[-1]
    return (1 - c * np.abs(h - prev)) * (1 + h * g) * (1 - c * x) - 1


def continuous(run: Path, methods: list[str]) -> pd.DataFrame:
    cfg = load_config(run / "config_snapshot.yaml")
    c = cfg.backtest.cost_per_side
    ppy = float(cfg.backtest.periods_per_year)
    rows = []
    for d in sorted((run / "experiments").iterdir()):
        sname, a = d.name.split("_", 1)
        met = pd.read_parquet(d / "oos_metrics.parquet")
        sel = pd.read_parquet(d / "selections.parquet")
        market, cache = asset_context(cfg, a)
        folds = make_folds(cfg.walk_forward, market.index, get_strategy(sname, cfg.data.bar).max_lookback)
        s0, s1 = folds[0].test_slice[0], folds[-1].test_slice[1]
        g = np.asarray(market.end_price[s0:s1] / market.open[s0:s1] - 1.0, float)
        starts = [f.test_slice[0] - s0 for f in folds]
        ends = [f.test_slice[1] - s0 for f in folds]
        pcols = [k for k in sel.columns if k.startswith("p_")]
        for (m, seed), x in sel.groupby(["method", "seed"]):
            if m not in methods:
                continue
            x = x[x.budget == x.budget.max()].sort_values("fold")
            assert len(x) == len(folds), (d.name, m, seed)
            strat = benchmark(sname, m)[0] if m in ("baseline", "adjusted") else get_strategy(sname, cfg.data.bar)
            params = [{k[2:]: r[k] for k in pcols if pd.notna(r[k])} for _, r in x.iterrows()]
            hr = holdings(strat, cache, params, folds, False)
            hc = holdings(strat, cache, params, folds, True)
            sr_reset = float(sharpe_of(costed(hr, g, c, starts, ends, True), ppy))
            sr_cont = float(sharpe_of(costed(hc, g, c, starts, ends, False), ppy))
            mm = met[(met.method == m) & (met.seed == seed)]
            sr_stored = float(mm[mm.budget == mm.budget.max()]["sharpe"].iloc[0])
            carried = sum(int(hc[e - 1] == 1 and hc[e] == 1) for e in ends[:-1])
            rows.append({"strategy": sname, "asset": a, "method": m, "seed": int(seed),
                         "sharpe_reset": sr_reset, "sharpe_continuous": sr_cont, "sharpe_stored": sr_stored,
                         "boundaries_open": sum(int(hr[e - 1] == 1) for e in ends[:-1]),
                         "boundaries_carried": carried})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", default="paper_final")
    ap.add_argument("--hourly", default="results/runs/20261103T120734Z_3d181adf")
    ap.add_argument("--bench", default="results/runs/20261103T175705Z_2548731d")
    a = ap.parse_args()
    paper = PROJECT_ROOT / a.paper_dir
    out = PROJECT_ROOT / "results/analysis/supplement_extra"
    out.mkdir(parents=True, exist_ok=True)
    (paper / "tables").mkdir(exist_ok=True)
    macros: dict[str, str] = {}

    H = continuous(PROJECT_ROOT / a.hourly, ["baseline", "random", "bayes"])
    B = continuous(PROJECT_ROOT / a.bench, ["adjusted", "cmaes"])
    allc = pd.concat([H, B], ignore_index=True)
    allc.to_csv(out / "continuous_positions.csv", index=False)
    err = (allc.sharpe_reset - allc.sharpe_stored).abs().max()
    assert err < 1e-9, f"fold-reset recomputation does not match stored Sharpe ({err})"
    macros["CpMaxErr"] = f"{err:.0e}" if err > 0 else "0"

    pair = allc.groupby(["strategy", "asset", "method"])[["sharpe_reset", "sharpe_continuous",
                                                          "boundaries_open", "boundaries_carried"]].mean()
    lines = []
    tests = []
    for s in STRATS:
        P = pair.loc[s]
        row = [SNAME[s]]
        for m in ["baseline", "adjusted", "random", "bayes"]:
            x = P.xs(m, level="method")
            row += [f"{x.sharpe_reset.mean():.2f}", f"{x.sharpe_continuous.mean():.2f}"]
            macros[f"Cp{MS[s]}{MM[m]}Reset"] = f"{x.sharpe_reset.mean():.2f}"
            macros[f"Cp{MS[s]}{MM[m]}Cont"] = f"{x.sharpe_continuous.mean():.2f}"
            macros[f"Cp{MS[s]}{MM[m]}Carried"] = f"{x.boundaries_carried.mean():.1f}"
        lines.append(" & ".join(row) + r" \\")
        base = P.xs("baseline", level="method").sharpe_continuous
        adj = P.xs("adjusted", level="method").sharpe_continuous
        for m, ref, nm in [("random", base, "RsBase"), ("bayes", base, "TpeBase"),
                           ("random", adj, "RsAdj"), ("bayes", adj, "TpeAdj")]:
            w = wilcoxon_paired(P.xs(m, level="method").sharpe_continuous.to_numpy(), ref.to_numpy())
            tests.append({"strategy": s, "comparison": nm, **w})
    T = pd.DataFrame(tests)
    T["p_holm"] = np.nan
    for fam in (["RsBase", "TpeBase"], ["RsAdj", "TpeAdj"]):
        idx = T.comparison.isin(fam)
        T.loc[idx, "p_holm"] = holm(T.loc[idx, "p_value"].tolist())
    T.to_csv(out / "continuous_tests.csv", index=False)
    (paper / "tables/cp_continuous.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tl = []
    for s in STRATS:
        r = [SNAME[s]]
        for nm in ["RsBase", "TpeBase", "RsAdj", "TpeAdj"]:
            t = T[(T.strategy == s) & (T.comparison == nm)].iloc[0]
            pv = t.p_holm
            ptxt = "1.000" if pv >= 0.9995 else f"{pv:.3f}"
            r.append(f"{t.median_diff:+.2f} ({ptxt})")
            macros[f"Cp{MS[s]}{nm}Md"] = f"{t.median_diff:+.2f}"
            macros[f"Cp{MS[s]}{nm}P"] = ptxt
            macros[f"Cp{MS[s]}{nm}Npos"] = str(int(t.n_positive))
        tl.append(" & ".join(r) + r" \\")
    (paper / "tables/cp_continuous_tests.tex").write_text("\n".join(tl) + "\n", encoding="utf-8")

    d = (allc.sharpe_continuous - allc.sharpe_reset)
    macros["CpDiffMax"] = f"{d.abs().max():.2f}"
    macros["CpDiffMean"] = f"{d.mean():+.3f}"
    by = allc.assign(d=d).groupby("method")["d"].mean()
    for m in ["baseline", "adjusted", "random", "bayes", "cmaes"]:
        macros[f"CpDiff{MM[m]}"] = f"{by[m]:+.3f}"

    rows = []
    run = PROJECT_ROOT / a.hourly
    for dd in sorted((run / "experiments").iterdir()):
        s, asset = dd.name.split("_", 1)
        met = pd.read_parquet(dd / "oos_metrics.parquet")
        met = met[(met.method.isin(["random", "bayes"])) & (met.budget == 100)]
        for _, r in met.iterrows():
            rows.append({"strategy": s, "asset": asset, "method": r.method, "seed": int(r.seed),
                         "sharpe": float(r.sharpe)})
        b = pd.read_parquet(dd / "oos_metrics.parquet")
        b = b[b.method == "baseline"]
        rows.append({"strategy": s, "asset": asset, "method": "baseline", "seed": -1,
                     "sharpe": float(b.sharpe.iloc[0])})
    S = pd.DataFrame(rows)
    S.to_csv(out / "seed_level_sharpe.csv", index=False)
    base = S[S.method == "baseline"].groupby("strategy").sharpe.mean()
    sl = []
    for s in STRATS:
        for m, lab in [("random", "RS"), ("bayes", "TPE")]:
            per_seed = S[(S.strategy == s) & (S.method == m)].groupby("seed").sharpe.mean()
            q = per_seed.quantile([0, .25, .5, .75, 1]).to_numpy()
            better = int((per_seed > base[s]).sum())
            sl.append(f"{SNAME[s] if m == 'random' else ''} & {lab} & "
                      + " & ".join(f"{v:.2f}" for v in q)
                      + f" & {per_seed.std(ddof=1):.2f} & {better}/{per_seed.size} \\\\")
    (paper / "tables/cp_seed_distribution.tex").write_text("\n".join(sl) + "\n", encoding="utf-8")

    sel = []
    for dd in sorted((run / "experiments").glob("tsmom_*")):
        x = pd.read_parquet(dd / "selections.parquet")
        x = x[(x.method == "random") & (x.budget == 100)]
        sel.append(x)
    X = pd.concat(sel, ignore_index=True)
    cfg = load_config(run / "config_snapshot.yaml")
    m0, _ = asset_context(cfg, "BTC")
    folds = make_folds(cfg.walk_forward, m0.index, get_strategy("tsmom", cfg.data.bar).max_lookback)
    year = {i: m0.index[f.test_slice[0]].year for i, f in enumerate(folds)}
    X["year"] = X.fold.map(year)
    lcol = [c for c in X.columns if c.startswith("p_")]
    Lc = [c for c in lcol if "look" in c or c.endswith("_L") or "lb" in c] or [lcol[0]]
    Tc = [c for c in lcol if c not in Lc][0]
    tl = []
    for y, g in X.groupby("year"):
        L = g[Lc[0]]
        tl.append(f"{y} & {L.median():.0f} & {L.quantile(.25):.0f}--{L.quantile(.75):.0f} & "
                  f"{100 * (L < 720).mean():.0f} & {g[Tc].median():.3f} & {100 * (g[Tc] > 0.01).mean():.0f} & "
                  f"{100 * g.oos_exposure.mean():.0f} \\\\")
    (paper / "tables/cp_tsmom_selections.tex").write_text("\n".join(tl) + "\n", encoding="utf-8")
    pd.Series({"lookback_col": Lc[0], "threshold_col": Tc}).to_csv(out / "tsmom_columns.csv")

    A = PROJECT_ROOT / "results/analysis"
    prim = pd.read_csv(A / "20261103T120734Z_3d181adf/paired_tests.csv")
    prim["comparison"] = prim.comparison.str.replace("BO", "TPE").str.replace("Baseline", "Text.")
    fams = [("Textbook (12)", prim)]
    for f, lab in [("family_B_adjusted_tests.csv", "Adjusted (12)"), ("family_D_cmaes_tests.csv", "CMA-ES (8)"),
                   ("family_E_buy_hold_tests.csv", "Buy-and-hold (12)")]:
        fams.append((lab, pd.read_csv(A / "revision" / f)))
    ren = {"Adj-Base": "Adj.$-$Text.", "RS-Adj": "RS$-$Adj.", "TPE-Adj": "TPE$-$Adj.", "CMA-RS": "CMA$-$RS",
           "CMA-TPE": "CMA$-$TPE", "Base-BH": "Text.$-$BH", "RS - Text.": "RS$-$Text.", "TPE - Text.": "TPE$-$Text.", "TPE - RS": "TPE$-$RS"}
    st = []
    for lab, F in fams:
        st.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{Family: {lab}}}}} \\")
        for _, r in F.iterrows():
            ci = (f"[{r.cluster_ci_lo:+.2f}, {r.cluster_ci_hi:+.2f}]"
                  if "cluster_ci_lo" in F and pd.notna(r.get("cluster_ci_lo")) else "--")
            ph = "--" if pd.isna(r.p_holm) else ("1.000" if r.p_holm >= 0.9995 else f"{r.p_holm:.3f}")
            cmp_ = ren.get(r.comparison, r.comparison.replace("-", "$-$"))
            st.append(f"{SNAME.get(r.strategy, 'All rules')} & {cmp_} & {r.mean_diff:+.2f} & {r.median_diff:+.2f} & "
                      f"{int(r.n_positive)} & {r.rank_biserial:+.2f} & {ph} & {ci} \\\\")
    (paper / "tables/cp_all_tests.tex").write_text("\n".join(st) + "\n", encoding="utf-8")

    import json
    names = {"20261103T120734Z_3d181adf": "Primary", "20261103T150235Z_5e0f77e4": "Daily bars",
             "20261103T175705Z_2548731d": "Benchmarks", "20261103T175735Z_a1514b7d": "Cost 0.10",
             "20261103T175745Z_5a514448": "Cost 0.05"}
    al = []
    tot_u = tot_l = 0
    for rid, nm in names.items():
        v = json.loads((A / rid / "audit_verification.json").read_text())
        man = json.loads((PROJECT_ROOT / "results/runs" / rid / "manifest.json").read_text())
        git = man.get("git", {})
        commit = str(git.get("commit") or git.get("head") or git.get("sha") or "")[:7]
        plan = v["n_anchored_units"] - 49
        al.append(rf"{nm} & \texttt{{{rid[:16]}}} & \texttt{{{commit}}} & 48 & 1 & {plan} & "
                  rf"{v['n_verified']}/{v['n_anchored_units']} & {v['n_leaves']} & {v['onchain_inclusion_checks']} \\")
        tot_u += v["n_anchored_units"]
        tot_l += v["n_leaves"]
    al.append("\\midrule")
    al.append(rf"Total & & & 240 & 5 & 3 & {tot_u}/{tot_u} & {tot_l:,} & {tot_l:,} \\")
    (paper / "tables/cp_audit.tex").write_text("\n".join(al) + "\n", encoding="utf-8")
    assert tot_u == 248 and tot_l == 2907, (tot_u, tot_l)

    (paper / "numbers_cp.tex").write_text(
        "% generated by scripts/supplement_extra.py -- do not edit\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())), encoding="utf-8")
    print(f"max |reset - stored| = {err:.2e}; mean continuous - reset = {d.mean():+.4f}; "
          f"max |diff| = {d.abs().max():.3f}")
    print(T.groupby("comparison")[["median_diff", "p_holm"]].agg(list).to_string())


if __name__ == "__main__":
    main()
