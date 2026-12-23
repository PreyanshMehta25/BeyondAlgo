from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyondalgo.strategies import STRATEGIES, IndicatorCache, get_strategy
from beyondalgo.strategies import indicators as ind

EXPECTED_BASELINES = {
    "bollinger": {"window": 20, "k": 2.0},
    "macd": {"fast": 12, "slow": 26, "signal": 9},
    "tsmom": {"lookback": 720, "threshold": 0.0},
    "ema": {"fast": 50, "slow": 200},
}


def test_sma_std_match_pandas():
    x = np.random.default_rng(0).normal(100, 5, 500)
    s = pd.Series(x)
    np.testing.assert_allclose(ind.sma(x, 20)[19:], s.rolling(20).mean().to_numpy()[19:], rtol=1e-12)
    np.testing.assert_allclose(ind.rolling_std(x, 20)[19:], s.rolling(20).std(ddof=0).to_numpy()[19:], rtol=1e-9)
    assert np.isnan(ind.sma(x, 20)[:19]).all()


def test_ema_matches_pandas_recursive():
    x = np.random.default_rng(1).normal(100, 5, 400)
    expect = pd.Series(x).ewm(span=12, adjust=False).mean().to_numpy()
    got = ind.ema(x, 12)
    assert np.isnan(got[:11]).all()
    np.testing.assert_allclose(got[11:], expect[11:], rtol=1e-12)


@pytest.mark.parametrize("fn,arg", [(ind.sma, 30), (ind.rolling_std, 30), (ind.ema, 30), (ind.pct_change, 30)])
def test_indicators_are_causal(fn, arg):
    x = np.random.default_rng(2).normal(100, 5, 600)
    full = fn(x, arg)
    for cut in (100, 333, 599):
        np.testing.assert_array_equal(fn(x[:cut], arg), full[:cut])


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_strategy_signals_are_causal(name, random_walk_bars):
    s = get_strategy(name)
    close = random_walk_bars["close"].to_numpy()
    full = s.desired_positions(IndicatorCache(close), s.baseline, 2500, 6000)
    for cut in (3000, 4500):
        part = s.desired_positions(IndicatorCache(close[:cut]), s.baseline, 2500, cut)
        np.testing.assert_array_equal(part, full[: cut - 2500])


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_baselines_are_fixed_and_immutable(name):
    s = get_strategy(name)
    assert dict(s.baseline) == EXPECTED_BASELINES[name]
    with pytest.raises(TypeError):
        s.baseline["x"] = 1
    s.validate_params(s.baseline)


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_out_of_bounds_and_wrong_params_rejected(name):
    s = get_strategy(name)
    p = dict(s.baseline)
    spec = s.space[0]
    p[spec.name] = spec.high + (1 if spec.kind == "int" else 0.5)
    with pytest.raises(ValueError):
        s.validate_params(p)
    with pytest.raises(ValueError):
        s.validate_params({**s.baseline, "extra": 1})


def test_ordered_ranges_guarantee_fast_below_slow():
    for name in ("macd", "ema"):
        sp = {p.name: p for p in get_strategy(name).space}
        assert sp["fast"].high < sp["slow"].low


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_warmup_covers_max_lookback(name, cfg):
    first_train = pd.Timestamp(cfg.walk_forward.first_train_start)
    warm = int((first_train - cfg.data.start_ts) / pd.Timedelta(hours=1))
    assert warm >= get_strategy(name).max_lookback
    s = get_strategy(name)
    close = 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.01, warm + 50)))
    extreme = {p.name: (int(p.high) if p.kind == "int" else p.high) for p in s.space}
    if name == "tsmom":
        extreme["threshold"] = 0.0
    if name == "bollinger":
        extreme["k"] = 1.0
    cache = IndicatorCache(close)
    if name == "bollinger":
        assert not np.isnan(cache.sma(extreme["window"])[warm])
    if name in ("macd", "ema"):
        assert not np.isnan(cache.ema(extreme["slow"])[warm])
    if name == "tsmom":
        assert not np.isnan(cache.roc(extreme["lookback"])[warm])


def test_bollinger_rule_logic():
    s = get_strategy("bollinger")
    close = np.full(60, 100.0)
    close[30] = 80.0
    close[31:34] = 85.0
    close[34:] = 100.0
    d = s.desired_positions(IndicatorCache(close), {"window": 20, "k": 2.0}, 0, 60)
    assert d[:30].sum() == 0
    assert d[30] == 1 and d[31:34].all()
    assert d[34] == 0


def test_tsmom_threshold_and_ema_rule():
    close = np.concatenate([np.full(50, 100.0), np.linspace(100, 150, 50)])
    t = get_strategy("tsmom").desired_positions(IndicatorCache(close), {"lookback": 24, "threshold": 0.05}, 0, 100)
    roc = close[24:] / close[:-24] - 1
    np.testing.assert_array_equal(t[24:], (roc > 0.05).astype(np.int8))
    assert t[:24].sum() == 0
    e = get_strategy("ema").desired_positions(IndicatorCache(close), {"fast": 5, "slow": 101}, 0, 100)
    assert e.sum() == 0


def test_macd_long_in_uptrend():
    close = np.concatenate([np.full(100, 100.0), 100 * np.exp(np.linspace(0, 0.5, 200))])
    d = get_strategy("macd").desired_positions(IndicatorCache(close), {"fast": 12, "slow": 26, "signal": 9}, 0, 300)
    assert d[:60].sum() == 0
    assert d[150:].mean() > 0.9


def test_indicator_cache_bounded_and_eviction_transparent():
    close = 100 * np.exp(np.cumsum(np.random.default_rng(4).normal(0, 0.01, 3000)))
    s = get_strategy("macd")
    small, big = IndicatorCache(close, max_entries=4), IndicatorCache(close)
    combos = [{"fast": f, "slow": l, "signal": g} for f in (5, 9) for l in (25, 40) for g in (4, 9)]
    for p in combos * 2:
        np.testing.assert_array_equal(s.desired_positions(small, p, 500, 3000), s.desired_positions(big, p, 500, 3000))
        assert len(small._memo) <= 4


DAILY_BASELINES = {
    "bollinger": {"window": 20, "k": 2.0},
    "macd": {"fast": 12, "slow": 26, "signal": 9},
    "tsmom": {"lookback": 30, "threshold": 0.0},
    "ema": {"fast": 20, "slow": 50},
}


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_daily_variants_same_rule_valid_space_and_warmup(name):
    from beyondalgo.config import PROJECT_ROOT, load_config
    d = get_strategy(name, "1D")
    h = get_strategy(name, "1h")
    assert type(d).desired_positions is type(h).desired_positions
    assert dict(d.baseline) == DAILY_BASELINES[name]
    d.validate_params(d.baseline)
    cfg = load_config(PROJECT_ROOT / "configs" / "experiment_daily.yaml")
    warm = int((pd.Timestamp(cfg.walk_forward.first_train_start) - cfg.data.start_ts) / pd.Timedelta(days=1))
    assert d.max_lookback <= warm
    if name in ("macd", "ema"):
        sp = {p.name: p for p in d.space}
        assert sp["fast"].high < sp["slow"].low


def test_unknown_bar_rejected():
    with pytest.raises(KeyError):
        get_strategy("ema", "5m")
