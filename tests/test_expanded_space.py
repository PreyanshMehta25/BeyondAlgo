
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyondalgo.config import PROJECT_ROOT, load_config
from beyondalgo.strategies import IndicatorCache, get_strategy
from beyondalgo.strategies.benchmarks import ADJUSTED
from beyondalgo.strategies.rules import EXPANDED_OF, EXPANDED_STRATEGIES
from beyondalgo.validation.walkforward import make_folds

NAMES = list(EXPANDED_STRATEGIES)


@pytest.mark.parametrize("name", NAMES)
def test_expanded_space_contains_textbook_and_adjusted(name):
    x = get_strategy(name)
    orig = get_strategy(EXPANDED_OF[name])
    x.validate_params(orig.baseline)
    x.validate_params(ADJUSTED[EXPANDED_OF[name]].baseline)


@pytest.mark.parametrize("name", NAMES)
def test_expanded_keeps_lower_bounds_and_contains_original_space(name):
    x = {p.name: p for p in get_strategy(name).space}
    for p in get_strategy(EXPANDED_OF[name]).space:
        assert x[p.name].low == p.low and x[p.name].high >= p.high
        assert x[p.name].kind == p.kind


@pytest.mark.parametrize("name", NAMES)
def test_expanded_within_warmup(name):
    assert get_strategy(name).max_lookback <= 2160


@pytest.mark.parametrize("name", NAMES)
def test_same_signals_as_original_inside_original_space(name, random_walk_bars):
    close = random_walk_bars["close"].to_numpy()
    x, o = get_strategy(name), get_strategy(EXPANDED_OF[name])
    rng = np.random.default_rng(7)
    for _ in range(5):
        p = {s.name: (int(rng.integers(s.low, s.high + 1)) if s.kind == "int" else float(rng.uniform(s.low, s.high)))
             for s in o.space}
        np.testing.assert_array_equal(x.desired_positions(IndicatorCache(close), p, 2500, 6000),
                                      o.desired_positions(IndicatorCache(close), p, 2500, 6000))


@pytest.mark.parametrize("name", ["macdx", "emax"])
def test_unordered_pairs_are_sorted_and_equal_pairs_stay_flat(name, random_walk_bars):
    close = random_walk_bars["close"].to_numpy()
    s = get_strategy(name)
    extra = {"signal": 9} if name == "macdx" else {}
    a = s.desired_positions(IndicatorCache(close), {"fast": 300, "slow": 120, **extra}, 2500, 6000)
    b = s.desired_positions(IndicatorCache(close), {"fast": 120, "slow": 300, **extra}, 2500, 6000)
    np.testing.assert_array_equal(a, b)
    eq = s.desired_positions(IndicatorCache(close), {"fast": 200, "slow": 200, **extra}, 2500, 6000)
    assert not eq.any()


@pytest.mark.parametrize("name", NAMES)
def test_expanded_signals_are_causal(name, random_walk_bars):
    s = get_strategy(name)
    close = random_walk_bars["close"].to_numpy()
    p = dict(ADJUSTED[EXPANDED_OF[name]].baseline)
    full = s.desired_positions(IndicatorCache(close), p, 2500, 6000)
    for cut in (3000, 4500):
        part = s.desired_positions(IndicatorCache(close[:cut]), p, 2500, cut)
        np.testing.assert_array_equal(part, full[: cut - 2500])


def test_expanded_folds_identical_to_primary_folds():
    cfg = load_config(PROJECT_ROOT / "configs/experiment_main.yaml")
    idx = pd.date_range("2018-10-01", "2024-04-01", freq="1h", tz="UTC", inclusive="left")
    base = make_folds(cfg.walk_forward, idx, get_strategy("tsmom").max_lookback)
    for name in NAMES:
        f = make_folds(cfg.walk_forward, idx, get_strategy(name).max_lookback)
        assert [(a.train_slice, a.test_slice) for a in f] == [(b.train_slice, b.test_slice) for b in base]
