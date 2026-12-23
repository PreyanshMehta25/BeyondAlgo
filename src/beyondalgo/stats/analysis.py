
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from scipy import stats

from beyondalgo.backtest.engine import sharpe_of
from beyondalgo.config import ExperimentConfig
from beyondalgo.experiments.tasks import asset_context, evaluate
from beyondalgo.optimization.optimizers import derive_seed, suggest
from beyondalgo.stats.inference import (bootstrap_mean_ci, deflated_sharpe, holm, pbo_cscv, sharpe_from_counts,
                                        stationary_bootstrap_counts, wilcoxon_paired)
from beyondalgo.strategies import get_strategy
from beyondalgo.validation.walkforward import make_folds

METHODS = ("baseline", "random", "bayes")
LABEL = {"baseline": "Textbook", "random": "RS", "bayes": "TPE"}


def load_table(run_dir: Path, name: str) -> pd.DataFrame:
    frames = []
    for d in sorted((run_dir / "experiments").iterdir()):
        df = pd.read_parquet(d / f"{name}.parquet")
        strat, asset = d.name.split("_", 1)
        df.insert(0, "asset", asset)
        df.insert(0, "strategy", strat)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def primary_runs(metrics: pd.DataFrame, budget: int) -> pd.DataFrame:
    return metrics[(metrics.method == "baseline") | (metrics.budget == budget)].copy()


def pair_summary(runs: pd.DataFrame, metric: str = "sharpe") -> pd.DataFrame:
    rows = []
    for (s, a), g in runs.groupby(["strategy", "asset"], sort=False):
        base = float(g.loc[g.method == "baseline", metric].iloc[0])
        row = {"strategy": s, "asset": a, "baseline": base}
        for m in ("random", "bayes"):
            v = g.loc[g.method == m, metric].to_numpy()
            row.update({f"{m}_mean": v.mean(), f"{m}_median": np.median(v), f"{m}_std": v.std(ddof=1),
                        f"{m}_q25": np.quantile(v, 0.25), f"{m}_q75": np.quantile(v, 0.75),
                        f"{m}_min": v.min(), f"{m}_max": v.max(), f"{m}_p_beat_base": float(np.mean(v > base)),
                        f"{m}_n": len(v)})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_tests(ps: pd.DataFrame, strategies: list[str]) -> pd.DataFrame:
    comps = [("random_mean", "baseline", "RS - Baseline"), ("bayes_mean", "baseline", "BO - Baseline"),
             ("bayes_mean", "random_mean", "BO - RS")]
    rows = []
    for s in strategies:
        g = ps[ps.strategy == s]
        for a, b, name in comps:
            rows.append({"strategy": s, "comparison": name, **wilcoxon_paired(g[a].to_numpy(), g[b].to_numpy())})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"].tolist())
    pooled = []
    rng = np.random.default_rng(20240101)
    for a, b, name in comps:
        d = ps[a].to_numpy() - ps[b].to_numpy()
        assets = ps["asset"].unique()
        by_asset = {x: d[(ps["asset"] == x).to_numpy()] for x in assets}
        means = []
        for _ in range(5000):
            pick = rng.choice(assets, size=len(assets), replace=True)
            means.append(np.concatenate([by_asset[x] for x in pick]).mean())
        lo, hi = np.quantile(means, [0.025, 0.975])
        pooled.append({"strategy": "pooled", "comparison": name, **wilcoxon_paired(ps[a].to_numpy(), ps[b].to_numpy()),
                       "cluster_ci_lo": lo, "cluster_ci_hi": hi})
    return pd.concat([out, pd.DataFrame(pooled)], ignore_index=True)


def block_bootstrap_pairs(daily: pd.DataFrame, budget: int, mean_block: int, n_boot: int, seed: int = 7) -> pd.DataFrame:
    d = daily[(daily.method == "baseline") | (daily.budget == budget)]
    dates = np.sort(d["date"].unique())
    counts = stationary_bootstrap_counts(len(dates), mean_block, n_boot, np.random.default_rng(seed))
    rows = []
    for (s, a), g in d.groupby(["strategy", "asset"], sort=False):
        wide = g.pivot_table(index=["method", "seed"], columns="date", values="ret").reindex(columns=dates)
        if wide.isna().any().any():
            raise ValueError(f"{s}/{a}: misaligned daily OOS series")
        R = wide.to_numpy()
        labels = wide.index.get_level_values("method").to_numpy()
        boot = sharpe_from_counts(counts, R, 365.0)
        point = sharpe_from_counts(np.ones((1, len(dates))), R, 365.0)[0]
        mean_of = {m: (boot[:, labels == m].mean(axis=1), point[labels == m].mean()) for m in METHODS}
        for name, x, y in (("RS - Baseline", "random", "baseline"), ("BO - Baseline", "bayes", "baseline"),
                           ("BO - RS", "bayes", "random")):
            diff = mean_of[x][0] - mean_of[y][0]
            rows.append({"strategy": s, "asset": a, "comparison": name, "point": mean_of[x][1] - mean_of[y][1],
                         "ci_lo": float(np.quantile(diff, 0.025)), "ci_hi": float(np.quantile(diff, 0.975))})
    out = pd.DataFrame(rows)
    out["excludes_zero"] = (out.ci_lo > 0) | (out.ci_hi < 0)
    out["sign"] = np.where(out.ci_lo > 0, "+", np.where(out.ci_hi < 0, "-", "0"))
    return out


def budget_table(sel: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    opt = sel[sel.method != "baseline"]
    is_ = opt.groupby(["strategy", "asset", "method", "seed", "budget"])["is_sharpe"].mean().reset_index()
    is_ = is_.groupby(["strategy", "method", "budget"])["is_sharpe"].mean()
    oos = metrics[metrics.method != "baseline"].groupby(["strategy", "method", "budget"])["sharpe"].mean()
    out = pd.concat([is_.rename("is_sharpe"), oos.rename("oos_sharpe")], axis=1).reset_index()
    base_is = sel[sel.method == "baseline"].groupby("strategy")["is_sharpe"].mean()
    out["baseline_is_sharpe"] = out["strategy"].map(base_is)
    return out


def is_vs_oos(sel: pd.DataFrame, budget: int) -> pd.DataFrame:
    d = sel[(sel.method == "baseline") | (sel.budget == budget)]
    rows = []
    for (s, m), g in d.groupby(["strategy", "method"]):
        rho = stats.spearmanr(g["is_sharpe"], g["oos_sharpe"]).statistic
        rows.append({"strategy": s, "method": m, "mean_is": g["is_sharpe"].mean(), "mean_oos_fold": g["oos_sharpe"].mean(),
                     "gap": g["is_sharpe"].mean() - g["oos_sharpe"].mean(), "spearman": rho, "n": len(g)})
    return pd.DataFrame(rows)


def _normalise(strategy: str, df: pd.DataFrame, bar: str = "1h") -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for p in get_strategy(strategy, bar).space:
        x = df[f"p_{p.name}"].astype(float)
        if p.log:
            out[p.name] = (np.log(x) - math.log(p.low)) / (math.log(p.high) - math.log(p.low))
        else:
            out[p.name] = (x - p.low) / (p.high - p.low)
    return out


def parameter_stability(sel: pd.DataFrame, budget: int, bar: str = "1h") -> pd.DataFrame:
    rows = []
    for (s, m), g in sel[(sel.method != "baseline") & (sel.budget == budget)].groupby(["strategy", "method"]):
        z = _normalise(s, g, bar)
        z[["asset", "seed", "fold"]] = g[["asset", "seed", "fold"]]
        cols = [p.name for p in get_strategy(s, bar).space]
        drift = (z.sort_values("fold").groupby(["asset", "seed"])[cols]
                 .apply(lambda x: x.diff().abs().mean().mean()).mean())
        disp = z.groupby(["asset", "fold"])[cols].std(ddof=1).mean().mean()
        b = _normalise(s, pd.DataFrame({f"p_{k}": [v] for k, v in get_strategy(s, bar).baseline.items()}), bar)
        dist = np.sqrt(((z[cols].to_numpy() - b[cols].to_numpy()) ** 2).mean(axis=1)).mean()
        rows.append({"strategy": s, "method": m, "fold_drift": drift, "seed_dispersion": disp, "dist_to_baseline": dist})
    return pd.DataFrame(rows)


def dsr_table(cfg: ExperimentConfig, sel: pd.DataFrame, trials: pd.DataFrame, budget: int) -> pd.DataFrame:
    ppy = cfg.backtest.periods_per_year
    cost = cfg.backtest.cost_per_side
    ann = math.sqrt(ppy)
    rows = []
    s_opt = sel[(sel.method != "baseline") & (sel.budget == budget)]
    tr = trials[trials.trial < budget]
    trial_groups = {k: v["value"].to_numpy() / ann for k, v in tr.groupby(["strategy", "asset", "method", "seed", "fold"])}
    for (s, a), g in s_opt.groupby(["strategy", "asset"]):
        strat = get_strategy(s, cfg.data.bar)
        market, cache = asset_context(cfg, a)
        folds = {f.fold_id: f for f in make_folds(cfg.walk_forward, market.index, strat.max_lookback)}
        names = [p.name for p in strat.space]
        for r in g.itertuples(index=False):
            params = {n: getattr(r, f"p_{n}") for n in names}
            params = strat.validate_params(params)
            ret = evaluate(strat, market, cache, params, folds[r.fold].train_slice, cost).returns
            d = deflated_sharpe(ret, trial_groups[(s, a, r.method, r.seed, r.fold)])
            rows.append({"strategy": s, "asset": a, "method": r.method, "seed": r.seed, "fold": r.fold, **d,
                         "oos_sharpe": r.oos_sharpe})
    return pd.DataFrame(rows)


def pbo_table(cfg: ExperimentConfig, n_configs: int = 100, n_partitions: int = 16) -> pd.DataFrame:
    cost = cfg.backtest.cost_per_side
    rows = []
    for s in cfg.strategies:
        strat = get_strategy(s, cfg.data.bar)
        sampler = optuna.samplers.RandomSampler(seed=derive_seed("pbo", s))
        study = optuna.create_study(sampler=sampler)
        configs = []
        for _ in range(n_configs):
            t = study.ask()
            configs.append({p.name: suggest(t, p) for p in strat.space})
            study.tell(t, 0.0)
        for a in cfg.data.assets:
            market, cache = asset_context(cfg, a)
            start = int(market.index.searchsorted(pd.Timestamp(cfg.walk_forward.first_train_start)))
            end = len(market)
            idx = market.index[start:end]
            cols = []
            for p in configs:
                r = evaluate(strat, market, cache, p, (start, end), cost).returns
                cols.append(pd.Series(np.log1p(r), index=idx).groupby(idx.floor("D")).sum().to_numpy())
            M = np.expm1(np.column_stack(cols))
            res = pbo_cscv(M, n_partitions)
            rows.append({"strategy": s, "asset": a, **res})
    return pd.DataFrame(rows)


def zero_cost_sharpe(cfg: ExperimentConfig, run_dir: Path) -> pd.DataFrame:
    ppy = float(cfg.backtest.periods_per_year)
    rows = []
    for d in sorted((run_dir / "experiments").iterdir()):
        s, a = d.name.split("_", 1)
        pos = pd.read_parquet(d / "positions.parquet")
        market, _ = asset_context(cfg, a)
        folds = make_folds(cfg.walk_forward, market.index, get_strategy(s, cfg.data.bar).max_lookback)
        s0, s1 = folds[0].test_slice[0], folds[-1].test_slice[1]
        g = market.end_price[s0:s1] / market.open[s0:s1] - 1.0
        for (m, seed), p in pos.groupby(["method", "seed"]):
            h = p.sort_values("t")["h"].to_numpy()
            rows.append({"strategy": s, "asset": a, "method": m, "seed": seed,
                         "sharpe_zero_cost": float(sharpe_of(h * g, ppy))})
    return pd.DataFrame(rows)


def mean_ci(x: np.ndarray, seed: int = 0) -> tuple[float, float]:
    return bootstrap_mean_ci(np.asarray(x), 5000, 0.05, np.random.default_rng(seed))
