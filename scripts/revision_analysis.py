
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt 
import numpy as np 
import optuna 
import pandas as pd 
import statsmodels.api as sm  

from beyondalgo.backtest.engine import Market, sharpe_of  
from beyondalgo.backtest.metrics import compute_metrics, max_drawdown 
from beyondalgo.config import PROJECT_ROOT, load_config  
from beyondalgo.experiments.tasks import asset_context, evaluate  
from beyondalgo.optimization.optimizers import derive_seed, suggest  
from beyondalgo.stats.inference import holm, wilcoxon_paired  
from beyondalgo.strategies import get_strategy  
from beyondalgo.validation.walkforward import make_folds  

STRATS = ["bollinger", "macd", "tsmom", "ema"]
SNAME = {"bollinger": "Bollinger MR", "macd": "MACD", "tsmom": "TSMOM", "ema": "EMA cross"}
MS = {"bollinger": "Boll", "macd": "Macd", "tsmom": "Tsmom", "ema": "Ema"}
COL = {"baseline": "#52514e", "adjusted": "#1baf7a", "random": "#2a78d6", "bayes": "#eb6834", "cmaes": "#6250d6"}
LBL = {"baseline": "Baseline", "adjusted": "Adjusted", "center": "Center", "grid": "Grid", "random": "RS",
       "bayes": "TPE", "cmaes": "CMA-ES", "bh": "Buy-and-hold"}

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.5, "pdf.fonttype": 42,
                     "savefig.bbox": "tight"})


class Macros:
    def __init__(self) -> None:
        self.items: dict[str, str] = {}

    def add(self, name: str, value, fmt: str = "{:.2f}") -> None:
        name = "Rv" + name
        assert name.isalpha(), name
        if isinstance(value, str):
            text = value
        else:
            text = fmt.format(value)
            if text.startswith("-"):
                text = "$-$" + text[1:]
        self.items[name] = text


def signed(x: float) -> str:
    return f"{x:+.2f}".replace("-", "$-$")


def fmt_p(p: float) -> str:
    return r"\ensuremath{<}0.001" if p < 0.001 else f"{p:.3f}"


def load(run: Path, name: str) -> pd.DataFrame:
    frames = []
    for d in sorted((run / "experiments").iterdir()):
        s, a = d.name.split("_", 1)
        df = pd.read_parquet(d / f"{name}.parquet")
        df.insert(0, "asset", a)
        df.insert(0, "strategy", s)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def primary(metrics: pd.DataFrame, seeds: range | None = None) -> pd.DataFrame:
    m = metrics[(metrics.budget == 0) | (metrics.budget == 100)]
    if seeds is not None:
        m = m[(m.seed < 0) | m.seed.isin(list(seeds))]
    return m


def pair_mean(m: pd.DataFrame, col: str = "sharpe") -> pd.DataFrame:
    return m.groupby(["strategy", "asset", "method"])[col].mean().unstack("method")


def tests(pairs: pd.DataFrame, comps: list[tuple[str, str, str]]) -> pd.DataFrame:
    rows = []
    for s in STRATS:
        g = pairs.loc[s]
        for a, b, name in comps:
            rows.append({"strategy": s, "comparison": name, **wilcoxon_paired(g[a].to_numpy(), g[b].to_numpy())})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["p_value"].tolist())
    return t




def buy_and_hold(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    cost = cfg.backtest.cost_per_side
    ppy = cfg.backtest.periods_per_year
    rows, daily = [], {}
    for a in cfg.data.assets:
        market, _ = asset_context(cfg, a)
        folds = make_folds(cfg.walk_forward, market.index)
        s0, s1 = folds[0].test_slice[0], folds[-1].test_slice[1]
        res = market.run(np.ones(s1 - s0, dtype=np.int8), s0, s1, cost)
        m = compute_metrics(res.returns, res.holdings, res.traded, None, ppy)
        wf = [market.run(np.ones(f.test_slice[1] - f.test_slice[0], dtype=np.int8), *f.test_slice, cost) for f in folds]
        r_wf = np.concatenate([w.returns for w in wf])
        lr = pd.Series(np.log1p(res.returns), index=res.index)
        d = np.expm1(lr.groupby(lr.index.floor("D")).sum())
        daily[a] = d
        rows.append({"asset": a, "bh_sharpe_hourly": m["sharpe"], "bh_net_return": m["net_return"],
                     "bh_ann_return": m["annualized_return"], "bh_mdd": m["max_drawdown"],
                     "bh_sharpe_daily": float(d.mean() / d.std(ddof=1) * math.sqrt(365)),
                     "always_long_wf_sharpe_hourly": float(sharpe_of(r_wf, float(ppy)))})
    return pd.DataFrame(rows), pd.DataFrame(daily)


def daily_sharpe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby(["strategy", "asset", "method", "seed"])["ret"].agg(
        lambda r: r.mean() / r.std(ddof=1) * math.sqrt(365) if r.std(ddof=1) > 0 else 0.0)
    return out.rename("sharpe_d").reset_index()


def alpha_beta(daily_h: pd.DataFrame, bh_daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (s, a, m), g in daily_h.groupby(["strategy", "asset", "method"]):
        y = g.groupby("date")["ret"].mean()
        x = bh_daily[a].reindex(y.index)
        ok = x.notna()
        X = sm.add_constant(x[ok].to_numpy())
        fit = sm.OLS(y[ok].to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        rows.append({"strategy": s, "asset": a, "method": m, "alpha_ann": fit.params[0] * 365,
                     "alpha_t": fit.tvalues[0], "beta": fit.params[1], "r2": fit.rsquared})
    return pd.DataFrame(rows)




def tsmom_years(H: Path, cfg) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    market, _ = asset_context(cfg, "BTC")
    folds = make_folds(cfg.walk_forward, market.index)
    idx = market.index[folds[0].test_slice[0]:folds[-1].test_slice[1]]
    years = pd.Series(idx.year.to_numpy())
    rows = []
    for d in sorted((H / "experiments").glob("tsmom_*")):
        a = d.name.split("_", 1)[1]
        daily = pd.read_parquet(d / "oos_daily.parquet")
        daily = daily[(daily.budget == 0) | (daily.budget == 100)].copy()
        daily["year"] = pd.to_datetime(daily["date"]).dt.year
        pos = pd.read_parquet(d / "positions.parquet")
        exposure = (pos.assign(year=years.to_numpy()[pos["t"].to_numpy()])
                    .groupby(["method", "seed", "year"])["h"].mean())
        trades = pd.read_parquet(d / "trades.parquet")
        trades["year"] = pd.to_datetime(trades["entry_time"]).dt.year
        tstats = trades.groupby(["method", "seed", "year"])["bars_held"].agg(["size", "mean"])
        for (m, seed, y), gy in daily.groupby(["method", "seed", "year"]):
            r = gy.sort_values("date")["ret"].to_numpy()
            n, hold = tstats.loc[(m, seed, y)] if (m, seed, y) in tstats.index else (0, np.nan)
            rows.append({"asset": a, "method": m, "seed": seed, "year": y,
                         "period_return": float(np.prod(1 + r) - 1),
                         "sharpe_d": float(r.mean() / r.std(ddof=1) * math.sqrt(365)) if r.std(ddof=1) > 0 else 0.0,
                         "mdd": max_drawdown(r), "exposure": float(exposure.loc[(m, seed, y)]),
                         "n_trades": int(n), "avg_hold_h": float(hold), "days": len(r)})
    yr = pd.DataFrame(rows)
    by_year = yr.groupby(["method", "year"])[["period_return", "sharpe_d", "mdd", "exposure", "n_trades",
                                              "avg_hold_h", "days"]].mean().reset_index()
    sel = load(H, "selections")
    sel = sel[(sel.strategy == "tsmom") & (sel.budget == 100)]
    look = sel.groupby("method")["p_lookback"].describe(percentiles=[0.25, 0.5, 0.75])
    per_fold = sel.groupby(["fold", "method"]).agg(lookback_median=("p_lookback", "median"),
                                                   threshold_median=("p_threshold", "median"),
                                                   exposure=("oos_exposure", "mean"),
                                                   oos_return=("oos_net_return", "mean")).reset_index()
    base = load(H, "selections")
    base = base[(base.strategy == "tsmom") & (base.method == "baseline")]
    bf = base.groupby("fold").agg(base_exposure=("oos_exposure", "mean"), base_return=("oos_net_return", "mean"))
    per_fold = per_fold.merge(bf, on="fold")
    return by_year, look, per_fold




def baseline_percentile(cfg, n_configs: int = 100) -> pd.DataFrame:
    cost = cfg.backtest.cost_per_side
    rows = []
    for s in STRATS:
        strat = get_strategy(s)
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=derive_seed("pbo", s)))
        configs = []
        for _ in range(n_configs):
            t = study.ask()
            configs.append({p.name: suggest(t, p) for p in strat.space})
            study.tell(t, 0.0)
        for a in cfg.data.assets:
            market, cache = asset_context(cfg, a)
            start = int(market.index.searchsorted(pd.Timestamp(cfg.walk_forward.first_train_start)))
            srs = []
            for p in [dict(strat.baseline)] + configs:
                r = evaluate(strat, market, cache, p, (start, len(market)), cost).returns
                srs.append(float(sharpe_of(r, float(cfg.backtest.periods_per_year))))
            base, others = srs[0], np.array(srs[1:])
            rows.append({"strategy": s, "asset": a, "baseline_sharpe": base,
                         "baseline_percentile": float((others < base).mean() * 100),
                         "median_config_sharpe": float(np.median(others))})
    return pd.DataFrame(rows)




def sharpe_aggregation(H: Path) -> pd.DataFrame:
    met = primary(load(H, "oos_metrics"))
    sel = load(H, "selections")
    sel = sel[(sel.budget == 0) | (sel.budget == 100)]
    conc = met.groupby(["strategy", "method"])["sharpe"].mean()
    fold_mean = sel.groupby(["strategy", "method"])["oos_sharpe"].mean()
    fold_median = sel.groupby(["strategy", "method"])["oos_sharpe"].median()
    zero = sel.groupby(["strategy", "method"])["oos_exposure"].apply(lambda e: float((e == 0).mean()))
    return pd.concat([conc.rename("concatenated"), fold_mean.rename("fold_mean"),
                      fold_median.rename("fold_median"), zero.rename("share_flat_folds")], axis=1).reset_index()



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hourly", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--c010", required=True)
    ap.add_argument("--c005", required=True)
    ap.add_argument("--paper-dir", default="paper")
    args = ap.parse_args()
    H, B, C10, C05 = (PROJECT_ROOT / x for x in (args.hourly, args.bench, args.c010, args.c005))
    cfg = load_config(H / "config_snapshot.yaml")
    out = PROJECT_ROOT / "results" / "analysis" / "revision"
    out.mkdir(parents=True, exist_ok=True)
    paper = PROJECT_ROOT / args.paper_dir
    M = Macros()

    mH, mB = load(H, "oos_metrics"), load(B, "oos_metrics")
    mC10, mC05 = load(C10, "oos_metrics"), load(C05, "oos_metrics")

    bH = mH[mH.method == "baseline"].set_index(["strategy", "asset"])["sharpe"]
    bB = mB[mB.method == "baseline"].set_index(["strategy", "asset"])["sharpe"]
    assert np.array_equal(bH.sort_index().to_numpy(), bB.sort_index().to_numpy()), "baseline differs across campaigns"
    M.add("BaselineIdentical", "identical")

    pH = pair_mean(primary(mH))
    pB = pair_mean(primary(mB))
    pH10 = pair_mean(primary(mH, range(10)))
    P = pd.concat([pH[["baseline", "random", "bayes"]], pB[["adjusted", "center", "grid", "cmaes"]],
                   pH10[["random", "bayes"]].add_suffix("10")], axis=1)
    P.to_csv(out / "benchmark_pairs_sharpe.csv")
    famB = tests(P, [("adjusted", "baseline", "Adj-Base"), ("random", "adjusted", "RS-Adj"),
                     ("bayes", "adjusted", "TPE-Adj")])
    famD = tests(P, [("cmaes", "random10", "CMA-RS"), ("cmaes", "bayes10", "CMA-TPE")])
    famB.to_csv(out / "family_B_adjusted_tests.csv", index=False)
    famD.to_csv(out / "family_D_cmaes_tests.csv", index=False)
    means = P.groupby(level="strategy").mean()
    lines = []
    for s in STRATS:
        mm = means.loc[s]
        tb = famB[famB.strategy == s].set_index("comparison")
        cells = [SNAME[s]] + [f"{mm[c]:.2f}".replace("-", "$-$") for c in
                              ("baseline", "adjusted", "center", "grid", "random", "bayes", "cmaes")]
        for c in ("Adj-Base", "RS-Adj", "TPE-Adj"):
            r = tb.loc[c]
            cells.append(f"{signed(r.median_diff)} ({fmt_p(r.p_holm)})")
        lines.append(" & ".join(cells) + r" \\")
        for c, key in (("baseline", "Base"), ("adjusted", "Adj"), ("center", "Ctr"), ("grid", "Grid"),
                       ("random", "Rs"), ("bayes", "Tpe"), ("cmaes", "Cma")):
            M.add(f"sr{MS[s]}{key}", mm[c])
        for c, key in (("Adj-Base", "AdjBase"), ("RS-Adj", "RsAdj"), ("TPE-Adj", "TpeAdj")):
            r = tb.loc[c]
            M.add(f"md{MS[s]}{key}", signed(r.median_diff))
            M.add(f"ph{MS[s]}{key}", fmt_p(r.p_holm))
            M.add(f"npos{MS[s]}{key}", str(int(r.n_positive)))
        td = famD[famD.strategy == s].set_index("comparison")
        for c, key in (("CMA-RS", "CmaRs"), ("CMA-TPE", "CmaTpe")):
            M.add(f"md{MS[s]}{key}", signed(td.loc[c].median_diff))
            M.add(f"ph{MS[s]}{key}", fmt_p(td.loc[c].p_holm))
    (paper / "tables" / "rv_benchmarks.tex").write_text("\n".join(lines) + "\n")
    M.add("nSigCma", str(int((famD.p_holm < 0.05).sum())))   
    sec = pd.concat([primary(mH), primary(mB[mB.method.isin(["adjusted", "center", "grid", "cmaes"])])])
    sec_tab = sec.groupby(["strategy", "method"])[["annualized_return", "max_drawdown", "turnover_per_year",
                                                   "exposure", "n_trades"]].mean()
    sec_tab.to_csv(out / "benchmark_secondary.csv")
    for s in STRATS:
        M.add(f"turn{MS[s]}Adj", sec_tab.loc[(s, "adjusted"), "turnover_per_year"], "{:.0f}")
        M.add(f"turn{MS[s]}Base", sec_tab.loc[(s, "baseline"), "turnover_per_year"], "{:.0f}")
        M.add(f"turn{MS[s]}Rs", sec_tab.loc[(s, "random"), "turnover_per_year"], "{:.0f}")

    levels = {"0.05": mC05, "0.10": mC10, "0.15": pd.concat([mH, mB[mB.method == "adjusted"]])}
    rows = []
    famC = []
    for lev, m in levels.items():
        pm = pair_mean(primary(m, range(10)))
        for s in STRATS:
            for meth in ("baseline", "adjusted", "random", "bayes"):
                g = primary(m, range(10))
                g = g[(g.strategy == s) & (g.method == meth)]
                rows.append({"cost": lev, "strategy": s, "method": meth, "sharpe": pm.loc[s][meth].mean(),
                             "ann_return": g.annualized_return.mean(), "mdd": g.max_drawdown.mean(),
                             "turnover": g.turnover_per_year.mean(),
                             "cost_drag_per_year": g.turnover_per_year.mean() * float(lev) / 100})
        if lev != "0.15":
            t = tests(pm, [("random", "baseline", "RS-Base"), ("bayes", "baseline", "TPE-Base")])
            t["cost"] = lev
            famC.append(t)
    cost_tab = pd.DataFrame(rows)
    zc = pd.read_csv(PROJECT_ROOT / "results" / "analysis" / H.name / "zero_cost_sharpe.csv")
    zc = zc[(zc.seed < 0) | (zc.seed < 10)]
    zpm = zc.groupby(["strategy", "asset", "method"])["sharpe_zero_cost"].mean().unstack("method")
    for s in STRATS:
        for meth in ("baseline", "random", "bayes"):
            cost_tab.loc[len(cost_tab)] = {"cost": "0.00", "strategy": s, "method": meth,
                                           "sharpe": zpm.loc[s][meth].mean(), "ann_return": np.nan, "mdd": np.nan,
                                           "turnover": np.nan, "cost_drag_per_year": 0.0}
    cost_tab.to_csv(out / "cost_sensitivity.csv", index=False)
    lev_word = {"0.00": "Zero", "0.05": "Five", "0.10": "Ten", "0.15": "Fifteen"}
    meth_word = {"baseline": "Base", "adjusted": "Adj", "random": "Rs", "bayes": "Tpe"}
    for r in cost_tab.itertuples(index=False):
        M.add(f"cs{MS[r.strategy]}{meth_word[r.method]}{lev_word[r.cost]}", r.sharpe)
    famC = pd.concat(famC, ignore_index=True)
    famC.to_csv(out / "family_C_cost_tests.csv", index=False)
    lines = []
    for s in STRATS:
        cells = [SNAME[s]]
        for lev in ("0.00", "0.05", "0.10", "0.15"):
            g = cost_tab[(cost_tab.cost == lev) & (cost_tab.strategy == s)].set_index("method")["sharpe"]
            cells.append(signed(g["random"] - g["baseline"]))
            M.add(f"adv{MS[s]}Rs{ {'0.00': 'Zero', '0.05': 'Five', '0.10': 'Ten', '0.15': 'Fifteen'}[lev] }"
                  .replace(" ", ""), signed(g["random"] - g["baseline"]))
            M.add(f"adv{MS[s]}Tpe{ {'0.00': 'Zero', '0.05': 'Five', '0.10': 'Ten', '0.15': 'Fifteen'}[lev] }"
                  .replace(" ", ""), signed(g["bayes"] - g["baseline"]))
        for lev in ("0.05", "0.10"):
            r = famC[(famC.cost == lev) & (famC.strategy == s) & (famC.comparison == "RS-Base")].iloc[0]
            cells.append(f"{fmt_p(r.p_holm)}")
            M.add(f"pc{MS[s]}{ {'0.05': 'Five', '0.10': 'Ten'}[lev] }", fmt_p(r.p_holm))
            M.add(f"npc{MS[s]}{ {'0.05': 'Five', '0.10': 'Ten'}[lev] }", str(int(r.n_positive)))
        lines.append(" & ".join(cells) + r" \\")
    (paper / "tables" / "rv_cost.tex").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.9), sharex=True)
    xs = [0.0, 0.05, 0.10, 0.15]
    for ax, s in zip(axes, STRATS):
        for meth in ("random", "bayes"):
            y = [cost_tab[(cost_tab.cost == f"{c:.2f}") & (cost_tab.strategy == s) & (cost_tab.method == meth)].sharpe.iloc[0]
                 - cost_tab[(cost_tab.cost == f"{c:.2f}") & (cost_tab.strategy == s) & (cost_tab.method == "baseline")].sharpe.iloc[0]
                 for c in xs]
            ax.plot(xs, y, marker="o" if meth == "random" else "s", ms=3, lw=1.4, color=COL[meth], label=LBL[meth])
        ya = [cost_tab[(cost_tab.cost == f"{c:.2f}") & (cost_tab.strategy == s) & (cost_tab.method == "adjusted")].sharpe.iloc[0]
              - cost_tab[(cost_tab.cost == f"{c:.2f}") & (cost_tab.strategy == s) & (cost_tab.method == "baseline")].sharpe.iloc[0]
              for c in xs[1:]]
        ax.plot(xs[1:], ya, marker="D", ms=3, lw=1.2, ls="--", color=COL["adjusted"], label="Adjusted baseline")
        ax.axhline(0, color="#8a8984", lw=0.6)
        ax.set_title(SNAME[s], loc="left", fontweight="bold")
        ax.set_xticks(xs, ["0", ".05", ".10", ".15"])
        ax.set_xlabel("Cost per side (%)")
    axes[0].set_ylabel("Sharpe gain vs. baseline")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(paper / "figures" / "rv_cost_sensitivity.pdf")
    plt.close(fig)

    bh, bh_daily = buy_and_hold(cfg)
    bh.to_csv(out / "buy_and_hold.csv", index=False)
    ew_equity = np.cumprod(1 + bh_daily.fillna(0.0), axis=0).mean(axis=1)
    ew = ew_equity.pct_change().fillna(ew_equity.iloc[0] - 1)
    M.add("ewSharpe", float(ew.mean() / ew.std(ddof=1) * math.sqrt(365)))
    M.add("ewReturn", float(ew_equity.iloc[-1] - 1) * 100, "{:.0f}")
    M.add("ewMdd", max_drawdown(ew.to_numpy()) * 100, "{:.1f}")
    M.add("bhSharpeMean", bh.bh_sharpe_daily.mean())
    M.add("bhSharpeHourlyMean", bh.bh_sharpe_hourly.mean())
    M.add("bhMddMean", bh.bh_mdd.mean() * 100, "{:.1f}")
    M.add("alwaysLongSharpeMean", bh.always_long_wf_sharpe_hourly.mean())
    dH = load(H, "oos_daily")
    dH = dH[(dH.budget == 0) | (dH.budget == 100)]
    ds = daily_sharpe(dH)
    dp = ds.groupby(["strategy", "asset", "method"])["sharpe_d"].mean().unstack("method")
    dp["bh"] = dp.index.get_level_values("asset").map(bh.set_index("asset").bh_sharpe_daily)
    famE = tests(dp, [("baseline", "bh", "Base-BH"), ("random", "bh", "RS-BH"), ("bayes", "bh", "TPE-BH")])
    famE.to_csv(out / "family_E_buy_hold_tests.csv", index=False)
    ab = alpha_beta(dH, bh_daily)
    ab.to_csv(out / "alpha_beta.csv", index=False)
    lines = []
    for s in STRATS:
        te = famE[famE.strategy == s].set_index("comparison")
        a = ab[ab.strategy == s].groupby("method")[["alpha_ann", "beta"]].mean()
        nsig = ab[(ab.strategy == s)].groupby("method")["alpha_t"].apply(lambda t: int((t > 1.96).sum()))
        cells = [SNAME[s]] + [f"{dp.loc[s][c].mean():.2f}".replace("-", "$-$") for c in ("bh", "baseline", "random", "bayes")]
        for c in ("Base-BH", "RS-BH", "TPE-BH"):
            cells.append(f"{signed(te.loc[c].median_diff)} ({fmt_p(te.loc[c].p_holm)})")
            M.add(f"md{MS[s]}{c.replace('-', '')}", signed(te.loc[c].median_diff))
            M.add(f"ph{MS[s]}{c.replace('-', '')}", fmt_p(te.loc[c].p_holm))
        cells += [f"{a.loc['baseline', 'beta']:.2f}", f"{100 * a.loc['baseline', 'alpha_ann']:.0f}".replace("-", "$-$"),
                  str(nsig.get("baseline", 0))]
        M.add(f"beta{MS[s]}Base", a.loc["baseline", "beta"])
        M.add(f"alpha{MS[s]}Base", 100 * a.loc["baseline", "alpha_ann"], "{:.0f}")
        M.add(f"alphaSig{MS[s]}Base", str(int(nsig.get("baseline", 0))))
        M.add(f"alphaSig{MS[s]}Rs", str(int(nsig.get("random", 0))))
        M.add(f"beta{MS[s]}Rs", a.loc["random", "beta"])
        lines.append(" & ".join(cells) + r" \\")
        exp = primary(mH)[(primary(mH).strategy == s)].groupby("method")["exposure"].mean()
        M.add(f"exp{MS[s]}Base", 100 * exp["baseline"], "{:.0f}")
    (paper / "tables" / "rv_buyhold.tex").write_text("\n".join(lines) + "\n")
    M.add("srDailyEmaBase", dp.loc["ema"]["baseline"].mean())
    M.add("srDailyBh", dp.loc["ema"]["bh"].mean())
    em_rows = []
    for (s, a, meth), g in primary(mH).groupby(["strategy", "asset", "method"]):
        e = g.exposure.mean()
        r = e * bh_daily[a].dropna()
        em_rows.append({"strategy": s, "asset": a, "method": meth, "exposure": e,
                        "em_ann_return": float(np.prod(1 + r) ** (365 / len(r)) - 1),
                        "strategy_ann_return": g.annualized_return.mean(), "em_mdd": max_drawdown(r.to_numpy()),
                        "strategy_mdd": g.max_drawdown.mean()})
    em = pd.DataFrame(em_rows)
    em.to_csv(out / "exposure_matched.csv", index=False)
    emg = em.groupby(["strategy", "method"])[["em_ann_return", "strategy_ann_return", "em_mdd", "strategy_mdd"]].mean()
    for s in STRATS:
        M.add(f"emRet{MS[s]}Base", 100 * emg.loc[(s, "baseline"), "em_ann_return"], "{:.1f}")
        M.add(f"stRet{MS[s]}Base", 100 * emg.loc[(s, "baseline"), "strategy_ann_return"], "{:.1f}")
        M.add(f"emMdd{MS[s]}Base", 100 * emg.loc[(s, "baseline"), "em_mdd"], "{:.1f}")
        M.add(f"stMdd{MS[s]}Base", 100 * emg.loc[(s, "baseline"), "strategy_mdd"], "{:.1f}")

    by_year, look, per_fold = tsmom_years(H, cfg)
    by_year.to_csv(out / "tsmom_by_year.csv", index=False)
    look.to_csv(out / "tsmom_lookbacks.csv")
    per_fold.to_csv(out / "tsmom_per_fold.csv", index=False)
    lines = []
    for y in sorted(by_year.year.unique()):
        g = by_year[by_year.year == y].set_index("method")
        cells = [str(y) + (" (Q1)" if y == 2024 else "")]
        for meth in ("baseline", "random", "bayes"):
            cells.append(f"{100 * g.loc[meth, 'period_return']:.0f}".replace("-", "$-$"))
        for meth in ("baseline", "random"):
            cells.append(f"{100 * g.loc[meth, 'exposure']:.0f}")
        cells.append(f"{g.loc['baseline', 'n_trades']:.0f}")
        cells.append(f"{g.loc['random', 'n_trades']:.0f}")
        lines.append(" & ".join(cells) + r" \\")
        for meth, key in (("baseline", "Base"), ("random", "Rs"), ("bayes", "Tpe")):
            M.add(f"ts{key}Ret{['Twenty', 'TwentyOne', 'TwentyTwo', 'TwentyThree', 'TwentyFour'][y - 2020]}",
                  100 * g.loc[meth, "period_return"], "{:.0f}")
            M.add(f"ts{key}Exp{['Twenty', 'TwentyOne', 'TwentyTwo', 'TwentyThree', 'TwentyFour'][y - 2020]}",
                  100 * g.loc[meth, "exposure"], "{:.0f}")
    (paper / "tables" / "rv_tsmom_years.tex").write_text("\n".join(lines) + "\n")
    for meth, key in (("random", "Rs"), ("bayes", "Tpe")):
        M.add(f"tsLook{key}Med", look.loc[meth, "50%"], "{:.0f}")
        M.add(f"tsLook{key}Q", look.loc[meth, "25%"], "{:.0f}")
        M.add(f"tsLook{key}Qh", look.loc[meth, "75%"], "{:.0f}")
    pf = per_fold[per_fold.method == "random"]
    M.add("tsFoldsShorter", str(int((pf.lookback_median < 720).sum())))
    M.add("tsFoldsLowerExp", str(int((pf.exposure < pf.base_exposure).sum())))
    M.add("tsFoldsWorse", str(int((pf.oos_return < pf.base_return).sum())))
    early = pf[pf.fold <= 7]  
    M.add("tsEarlyGap", 100 * (early.base_return.mean() - early.oos_return.mean()), "{:.1f}")
    late = pf[pf.fold > 7]
    M.add("tsLateGap", 100 * (late.base_return.mean() - late.oos_return.mean()), "{:.1f}")

    fig, ax1 = plt.subplots(figsize=(3.5, 2.0))
    folds = pf.fold.to_numpy()
    ax1.bar(folds - 0.2, 100 * pf.base_return, width=0.4, color=COL["baseline"], label="Baseline OOS return")
    ax1.bar(folds + 0.2, 100 * pf.oos_return, width=0.4, color=COL["random"], label="RS OOS return (seed mean)")
    ax1.set_ylabel("Fold OOS return (%)")
    ax1.set_xlabel("Fold (quarter, 2020Q1 = 0)")
    ax2 = ax1.twinx()
    ax2.plot(folds, pf.lookback_median, color=COL["bayes"], marker="o", ms=2.5, lw=1, label="RS median lookback (h)")
    ax2.axhline(720, color=COL["bayes"], ls=":", lw=0.8)
    ax2.set_yscale("log")
    ax2.set_ylabel("Selected lookback (h)")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.22), fontsize=6.5)
    fig.savefig(paper / "figures" / "rv_tsmom_folds.pdf")
    plt.close(fig)

    bp = baseline_percentile(cfg)
    bp.to_csv(out / "baseline_percentile.csv", index=False)
    for s in STRATS:
        M.add(f"basePct{MS[s]}", bp[bp.strategy == s].baseline_percentile.median(), "{:.0f}")

    selH = load(H, "selections")
    selH = selH[selH.budget == 100]
    flat = selH.assign(flat=selH.is_sharpe == 0).groupby(["strategy", "method"])["flat"].mean()
    flat.to_csv(out / "flat_training_selections.csv")
    for s in STRATS:
        M.add(f"flatTrain{MS[s]}", 100 * flat.loc[s].max(), "{:.1f}")

    agg = sharpe_aggregation(H)
    agg.to_csv(out / "sharpe_aggregation.csv", index=False)
    lines = []
    for s in STRATS:
        for i, meth in enumerate(("baseline", "random", "bayes")):
            r = agg[(agg.strategy == s) & (agg.method == meth)].iloc[0]
            lines.append(" & ".join([SNAME[s] if i == 0 else "", LBL[meth], f"{r.concatenated:.2f}".replace("-", "$-$"),
                                     f"{r.fold_mean:.2f}".replace("-", "$-$"), f"{r.fold_median:.2f}".replace("-", "$-$"),
                                     f"{100 * r.share_flat_folds:.0f}"]) + r" \\")
    (paper / "tables" / "rv_sharpe_aggregation.tex").write_text("\n".join(lines) + "\n")

    (paper / "numbers_rv.tex").write_text("% AUTO-GENERATED by scripts/revision_analysis.py\n" + "\n".join(
        f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items.items())) + "\n")
    (out / "macros.json").write_text(json.dumps(M.items, indent=2))
    print(f"revision analysis: {len(M.items)} macros -> {out}")


if __name__ == "__main__":
    main()
