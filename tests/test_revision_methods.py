from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyondalgo.experiments.campaign import build_plan, make_tasks
from beyondalgo.experiments.tasks import Task, run_task
from beyondalgo.optimization.optimizers import optimize
from beyondalgo.strategies import IndicatorCache, STRATEGIES, get_strategy
from beyondalgo.strategies.benchmarks import ADJUSTED, GRIDS, benchmark, center_params, grid_points

ADJ = {"bollinger": {"window": 480, "k": 2.0}, "macd": {"fast": 288, "slow": 624, "signal": 216},
       "tsmom": {"lookback": 720, "threshold": 0.0}, "ema": {"fast": 480, "slow": 1200}}


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_adjusted_baselines_are_daily_textbook_times_24_and_warm(name):
    s = ADJUSTED[name]
    assert dict(s.baseline) == ADJ[name]
    s.validate_params(s.baseline)
    assert s.max_lookback <= 2208
    assert type(s).desired_positions is type(get_strategy(name)).desired_positions


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_center_and_grid_inside_search_space(name):
    s = get_strategy(name)
    s.validate_params(center_params(s))
    pts = grid_points(name)
    assert len(pts) == int(np.prod([len(v) for v in GRIDS[name].values()]))
    for p in pts:
        s.validate_params(p)


def test_center_values():
    assert center_params(get_strategy("tsmom")) == {"lookback": 227, "threshold": 0.1}
    assert center_params(get_strategy("bollinger")) == {"window": 55, "k": 2.25}


def test_adjusted_signal_tracks_daily_indicator():
    rng = np.random.default_rng(11)
    hourly = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, 24 * 400)))
    daily = hourly[23::24]
    h = IndicatorCache(hourly).sma(480)[23::24]
    d = IndicatorCache(daily).sma(20)
    ok = ~np.isnan(h) & ~np.isnan(d)
    assert np.corrcoef(h[ok], d[ok])[0, 1] > 0.99


def test_cmaes_reproducible_and_valid():
    s = get_strategy("macd")

    def obj(p):
        return -abs(p["fast"] - 10) - abs(p["slow"] - 30) - abs(p["signal"] - 7)

    a = optimize(s, obj, "cmaes", 30, seed=5)
    b = optimize(s, obj, "cmaes", 30, seed=5)
    assert a.params == b.params
    for p in a.params:
        s.validate_params(p)
    assert optimize(s, obj, "cmaes", 15, seed=5).params == a.params[:15]


def test_benchmark_tasks_run(cfg):
    from dataclasses import replace
    small = replace(cfg, optimization=replace(cfg.optimization, benchmarks=("baseline", "adjusted", "center", "grid"),
                                              methods=()))
    tasks = make_tasks(small, [("bollinger", "LTC")])
    assert [t.method for t in tasks] == ["baseline", "adjusted", "center", "grid"]
    out = run_task(small, Task("bollinger", "LTC", "grid", -1))
    assert (out["trials"].groupby("fold").size() == len(grid_points("bollinger"))).all()
    adj = run_task(small, Task("bollinger", "LTC", "adjusted", -1))
    assert (adj["selections"]["p_window"] == 480).all()
    base = run_task(small, Task("bollinger", "LTC", "baseline", -1))
    np.testing.assert_array_equal(adj["oos_daily"]["date"].to_numpy(), base["oos_daily"]["date"].to_numpy())
    with pytest.raises(ValueError):
        benchmark("ema", "adjusted", "1D")


def test_plan_counts(cfg):
    plan = build_plan(cfg, "test")
    assert plan["n_experiments"] == 48 and plan["n_folds"] == 17
    assert plan["n_tasks"] == 48 * 61
    assert plan["expected_optimizer_runs"] == 48 * 60 * 17 == 48960
    assert plan["expected_training_backtests_by_optimizers"] == 4896000
