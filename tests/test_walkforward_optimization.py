from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyondalgo.experiments.tasks import Task, asset_context, evaluate, run_task
from beyondalgo.optimization.optimizers import derive_seed, optimize
from beyondalgo.strategies import get_strategy
from beyondalgo.validation.walkforward import make_folds


def _index(cfg):
    return pd.date_range(cfg.data.start, cfg.data.end, freq="1h", inclusive="left", tz="UTC")


def test_fold_boundaries_chronological_and_disjoint(cfg):
    idx = _index(cfg)
    folds = make_folds(cfg.walk_forward, idx, max_lookback=2160)
    assert len(folds) == 17
    assert folds[0].test_start == pd.Timestamp("2020-01-01", tz="UTC")
    assert folds[-1].test_end == pd.Timestamp("2024-04-01", tz="UTC")
    for f in folds:
        assert f.train_slice[1] == f.test_slice[0]
        assert f.train_slice[0] < f.train_slice[1] < f.test_slice[1]
        assert idx[f.train_slice[1] - 1] < f.test_start
    tests = [f.test_slice for f in folds]
    for (a0, a1), (b0, b1) in zip(tests, tests[1:]):
        assert a1 == b0
    assert tests[-1][1] == len(idx)


def test_folds_fail_without_warmup(cfg):
    idx = _index(cfg)
    with pytest.raises(ValueError):
        make_folds(cfg.walk_forward, idx, max_lookback=5000)


def test_seed_reproducibility_and_budget():
    s = get_strategy("ema")

    def obj(p):
        return -((p["fast"] - 30) ** 2) - ((p["slow"] - 250) / 10) ** 2

    for method in ("random", "bayes"):
        a = optimize(s, obj, method, 40, seed=123)
        b = optimize(s, obj, method, 40, seed=123)
        c = optimize(s, obj, method, 40, seed=124)
        assert len(a.values) == 40
        assert a.params == b.params and np.array_equal(a.values, b.values)
        assert a.params != c.params
        for p in a.params:
            s.validate_params(p)


def test_budget_prefix_equals_smaller_run():
    s = get_strategy("bollinger")

    def obj(p):
        return -abs(p["window"] - 40) - abs(p["k"] - 2.2)

    for method in ("random", "bayes"):
        full = optimize(s, obj, method, 40, seed=9)
        short = optimize(s, obj, method, 20, seed=9)
        assert full.params[:20] == short.params
        assert full.best_index(20) == short.best_index(20)


def test_bayes_beats_random_on_smooth_objective():
    s = get_strategy("ema")

    def obj(p):
        return -((p["fast"] - 30) ** 2) - ((p["slow"] - 250) / 10) ** 2

    rs = [optimize(s, obj, "random", 60, seed=k).values.max() for k in range(8)]
    bo = [optimize(s, obj, "bayes", 60, seed=k).values.max() for k in range(8)]
    assert np.mean(bo) > np.mean(rs)


def test_derive_seed_deterministic():
    assert derive_seed(0, 1, "ema", "BTC", 3) == derive_seed(0, 1, "ema", "BTC", 3)
    assert derive_seed(0, 1, "ema", "BTC", 3) != derive_seed(0, 1, "ema", "BTC", 4)


def test_objective_cannot_see_test_data(cfg):
    market, cache = asset_context(cfg, "BTC")
    s = get_strategy("ema")
    f = make_folds(cfg.walk_forward, market.index, s.max_lookback)[5]
    base = evaluate(s, market, cache, s.baseline, f.train_slice, 0.0015).returns.copy()

    from beyondalgo.backtest.engine import Market
    from beyondalgo.strategies import IndicatorCache
    from beyondalgo.data.pipeline import load_bars
    bars = load_bars(cfg.data, "BTC").copy()
    te0 = f.test_slice[0]
    bars.iloc[te0 + 1:, bars.columns.get_indexer(["open", "high", "low", "close"])] *= 3.0
    bars.iloc[te0, bars.columns.get_loc("close")] *= 3.0
    m2 = Market(bars)
    corrupted = evaluate(s, m2, IndicatorCache(bars["close"].to_numpy()), s.baseline, f.train_slice, 0.0015).returns
    np.testing.assert_array_equal(base, corrupted)


@pytest.mark.slow
def test_run_task_outputs_and_reproducibility(cfg):
    from dataclasses import replace
    small = replace(cfg, optimization=replace(cfg.optimization, n_trials=12, budget_checkpoints=(6, 12)))
    a = run_task(small, Task("tsmom", "ETH", "bayes", 3))
    b = run_task(small, Task("tsmom", "ETH", "bayes", 3))
    pd.testing.assert_frame_equal(a["selections"], b["selections"])
    pd.testing.assert_frame_equal(a["oos_metrics"], b["oos_metrics"])
    assert len(a["trials"]) == 17 * 12
    assert set(a["selections"]["budget"]) == {6, 12}
    assert (a["trials"].groupby("fold").size() == 12).all()
    base = run_task(small, Task("tsmom", "ETH", "baseline", -1))
    sel = base["selections"]
    assert (sel["p_lookback"] == 720).all() and (sel["p_threshold"] == 0.0).all()
    pos_a = a["positions"]; pos_b = base["positions"]
    oos_hours = int((pd.Timestamp("2024-04-01", tz="UTC") - pd.Timestamp("2020-01-01", tz="UTC")) / pd.Timedelta(hours=1))
    assert len(pos_a) == len(pos_b) == oos_hours
    da = a["oos_daily"].query("budget == 12")["date"].to_numpy()
    db = base["oos_daily"]["date"].to_numpy()
    np.testing.assert_array_equal(da, db)
