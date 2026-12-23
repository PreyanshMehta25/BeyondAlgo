
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from beyondalgo.backtest.engine import Market, WindowResult, sharpe_of, trade_log
from beyondalgo.backtest.metrics import compute_metrics
from beyondalgo.config import ExperimentConfig
from beyondalgo.data.pipeline import load_bars
from beyondalgo.optimization.optimizers import derive_seed, optimize
from beyondalgo.strategies import IndicatorCache, Strategy, get_strategy
from beyondalgo.strategies.benchmarks import BENCHMARKS, benchmark, grid_points
from beyondalgo.validation.walkforward import Fold, make_folds

_ASSET_CACHE: dict[tuple[str, str, str], tuple[Market, IndicatorCache]] = {}


def asset_context(cfg: ExperimentConfig, asset: str) -> tuple[Market, IndicatorCache]:
    key = (cfg.data.processed_dir, cfg.data.bar, asset)
    if key not in _ASSET_CACHE:
        bars = load_bars(cfg.data, asset, verify=True)
        _ASSET_CACHE[key] = (Market(bars), IndicatorCache(bars["close"].to_numpy()))
    return _ASSET_CACHE[key]


def evaluate(strategy: Strategy, market: Market, cache: IndicatorCache, params: Mapping[str, float],
             window: tuple[int, int], cost: float) -> WindowResult:
    s, e = window
    desired = strategy.desired_positions(cache, params, s, e)
    return market.run(desired, s, e, cost)


@dataclass(frozen=True)
class Task:
    strategy: str
    asset: str
    method: str
    seed: int

    @property
    def experiment(self) -> str:
        return f"{self.strategy}_{self.asset}"


def _daily(returns: np.ndarray, index: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(np.log1p(returns), index=index)
    return np.expm1(s.groupby(s.index.floor("D")).sum())


def run_task(cfg: ExperimentConfig, task: Task) -> dict[str, pd.DataFrame]:
    is_benchmark = task.method in BENCHMARKS
    if is_benchmark:
        strategy, fixed = benchmark(task.strategy, task.method, cfg.data.bar)
    else:
        strategy, fixed = get_strategy(task.strategy, cfg.data.bar), None
    market, cache = asset_context(cfg, task.asset)
    space_strategy = get_strategy(task.strategy, cfg.data.bar)
    folds = make_folds(cfg.walk_forward, market.index, max(space_strategy.max_lookback, strategy.max_lookback))
    cost = cfg.backtest.cost_per_side
    ppy = float(cfg.backtest.periods_per_year)
    budgets = (0,) if is_benchmark else cfg.optimization.budget_checkpoints
    primary = max(budgets)

    trial_rows: list[dict] = []
    sel_rows: list[dict] = []
    oos: dict[int, list[WindowResult]] = {b: [] for b in budgets}

    for fold in folds:
        def objective(p: Mapping[str, float], _f: Fold = fold) -> float:
            res = evaluate(strategy, market, cache, p, _f.train_slice, cost)
            return float(sharpe_of(res.returns, ppy))

        if fixed is not None:
            chosen = {0: (dict(fixed), objective(fixed), -1)}
        elif task.method == "grid":
            points = grid_points(task.strategy)
            values = [objective(p) for p in points]
            for i, (p, v) in enumerate(zip(points, values)):
                trial_rows.append({"fold": fold.fold_id, "trial": i, "value": v, **{f"p_{k}": x for k, x in p.items()}})
            bi = int(np.argmax(values))
            chosen = {0: (points[bi], float(values[bi]), bi)}
        else:
            seed = derive_seed(cfg.optimization.seed_offset, task.seed, task.strategy, task.asset, fold.fold_id)
            trace = optimize(strategy, objective, task.method, cfg.optimization.n_trials, seed,
                             cfg.optimization.tpe_n_startup_trials)
            for i, (p, v) in enumerate(zip(trace.params, trace.values)):
                trial_rows.append({"fold": fold.fold_id, "trial": i, "value": v, **{f"p_{k}": x for k, x in p.items()}})
            chosen = {}
            for b in budgets:
                bi = trace.best_index(b)
                chosen[b] = (trace.params[bi], float(trace.values[bi]), bi)

        for b, (params, is_value, idx) in chosen.items():
            res = evaluate(strategy, market, cache, params, fold.test_slice, cost)
            oos[b].append(res)
            m = compute_metrics(res.returns, res.holdings, res.traded, None, ppy)
            sel_rows.append({
                "fold": fold.fold_id, "budget": b, "trial_index": idx, "is_sharpe": is_value,
                "oos_sharpe": m["sharpe"], "oos_net_return": m["net_return"], "oos_exposure": m["exposure"],
                "oos_turnover_per_year": m["turnover_per_year"],
                **{f"p_{k}": x for k, x in params.items()},
            })

    metric_rows, daily_frames = [], []
    trades = pd.DataFrame()
    holdings = None
    for b in budgets:
        r = np.concatenate([w.returns for w in oos[b]])
        h = np.concatenate([w.holdings for w in oos[b]])
        tr = np.concatenate([w.traded for w in oos[b]])
        idx = oos[b][0].index.append([w.index for w in oos[b][1:]])
        logs = [trade_log(w, market, f.test_slice[0]).assign(fold=f.fold_id) for w, f in zip(oos[b], folds)]
        nonempty = [x for x in logs if len(x)]
        tl = pd.concat(nonempty, ignore_index=True) if nonempty else logs[0]
        metric_rows.append({"budget": b, **compute_metrics(r, h, tr, tl, ppy)})
        d = _daily(r, idx)
        daily_frames.append(pd.DataFrame({"budget": b, "date": d.index, "ret": d.to_numpy(np.float64)}))
        if b == primary:
            trades = tl
            holdings = h

    def tag(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.insert(0, "seed", task.seed)
        df.insert(0, "method", task.method)
        return df

    return {
        "trials": tag(pd.DataFrame(trial_rows)) if trial_rows else pd.DataFrame(),
        "selections": tag(pd.DataFrame(sel_rows)),
        "oos_metrics": tag(pd.DataFrame(metric_rows)),
        "oos_daily": tag(pd.concat(daily_frames, ignore_index=True)),
        "trades": tag(trades),
        "positions": tag(pd.DataFrame({"budget": primary, "t": np.arange(holdings.size, dtype=np.int32),
                                       "h": holdings})),
    }
