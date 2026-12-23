from __future__ import annotations

import math

import numpy as np
import pytest

from beyondalgo.backtest.engine import Market, sharpe_of, trade_log
from beyondalgo.backtest.metrics import compute_metrics, max_drawdown, sharpe, sortino
from tests.conftest import make_bars


def _market(open_, close=None):
    open_ = np.asarray(open_, dtype=float)
    close = open_ if close is None else np.asarray(close, dtype=float)
    return Market(make_bars(close, open_=open_))


def test_next_open_execution_timing():
    m = _market([100, 100, 110, 121, 121])
    desired = np.array([1, 1, 1, 1, 1], dtype=np.int8)
    res = m.run(desired, 0, 5, cost=0.0)
    assert res.holdings.tolist() == [0, 1, 1, 1, 1]
    np.testing.assert_allclose(res.returns, [0.0, 0.10, 0.10, 0.0, 0.0])


def test_signal_at_bar_does_not_capture_same_bar_return():
    m = _market([100, 200, 200])
    res = m.run(np.array([0, 1, 0], dtype=np.int8), 0, 3, cost=0.0)
    assert res.returns.sum() == 0.0


def test_transaction_costs_exact_round_trip():
    c = 0.0015
    m = _market([100, 100, 100, 100])
    res = m.run(np.array([1, 1, 0, 0], dtype=np.int8), 0, 4, cost=c)
    total = np.prod(1 + res.returns) - 1
    assert total == pytest.approx((1 - c) ** 2 - 1, rel=1e-12)
    assert res.traded.sum() == 2.0
    assert res.returns[1] == pytest.approx(-c) and res.returns[3] == pytest.approx(-c)


def test_forced_exit_at_window_end_and_final_bar_uses_close():
    c = 0.001
    m = _market([100, 100, 100], close=[100, 100, 105])
    res = m.run(np.array([1, 1, 1], dtype=np.int8), 0, 3, cost=c)
    assert res.holdings.tolist() == [0, 1, 1]
    assert np.prod(1 + res.returns) == pytest.approx((1 - c) * (105 / 100) * (1 - c))
    assert res.traded.tolist() == [0.0, 1.0, 1.0]


def test_window_starts_flat_regardless_of_history():
    m = _market(np.linspace(100, 120, 50))
    res = m.run(np.ones(20, dtype=np.int8), 30, 50, cost=0.0)
    assert res.holdings[0] == 0 and res.returns[0] == 0.0


def test_zero_trade_configuration():
    m = _market(np.linspace(100, 120, 50))
    res = m.run(np.zeros(50, dtype=np.int8), 0, 50, cost=0.001)
    assert (res.returns == 0).all() and res.traded.sum() == 0
    tl = trade_log(res, m, 0)
    met = compute_metrics(res.returns, res.holdings, res.traded, tl, 8760)
    assert met["sharpe"] == 0.0 and met["n_trades"] == 0 and met["net_return"] == 0.0
    assert math.isnan(met["win_rate"]) and met["max_drawdown"] == 0.0
    assert sharpe_of(res.returns, 8760.0) == 0.0


def test_position_accounting_and_trade_log_consistency(random_walk_bars):
    m = Market(random_walk_bars)
    rng = np.random.default_rng(5)
    desired = (rng.random(1000) < 0.4).astype(np.int8)
    res = m.run(desired, 1000, 2000, cost=0.0015)
    np.testing.assert_array_equal(res.holdings[1:], desired[:-1])
    tl = trade_log(res, m, 1000)
    assert np.prod(1 + tl["net_return"]) == pytest.approx(np.prod(1 + res.returns), rel=1e-10)
    assert tl["bars_held"].sum() == res.holdings.sum()
    assert res.traded.sum() == pytest.approx(2 * len(tl))


def test_rejects_invalid_positions_and_windows(random_walk_bars):
    m = Market(random_walk_bars)
    with pytest.raises(ValueError):
        m.run(np.full(10, -1, dtype=np.int8), 0, 10, 0.0)
    with pytest.raises(ValueError):
        m.run(np.zeros(5, dtype=np.int8), 0, 10, 0.0)
    with pytest.raises(ValueError):
        m.run(np.zeros(10, dtype=np.int8), len(m) - 5, len(m) + 5, 0.0)


def test_metrics_known_values():
    r = np.array([0.1, -0.05, 0.02, -0.1, 0.03])
    assert max_drawdown(r) == pytest.approx((1.1 * 0.95 * 1.02 * 0.9) / (1.1) - 1)
    assert sharpe(r, 1) == pytest.approx(r.mean() / r.std(ddof=1))
    assert sharpe_of(r, 1.0) == pytest.approx(sharpe(r, 1))
    dd = math.sqrt(np.mean(np.minimum(r, 0) ** 2))
    assert sortino(r, 1) == pytest.approx(r.mean() / dd)
    met = compute_metrics(r, np.ones(5), np.zeros(5), None, 5)
    assert met["net_return"] == pytest.approx(np.prod(1 + r) - 1)
    assert met["annualized_return"] == pytest.approx(met["net_return"])
    assert met["calmar"] == pytest.approx(met["annualized_return"] / abs(met["max_drawdown"]))


def test_profit_factor_and_win_rate():
    import pandas as pd
    tl = pd.DataFrame({"net_return": [0.1, -0.05, 0.02, -0.01]})
    met = compute_metrics(np.zeros(4), np.zeros(4), np.zeros(4), tl, 8760)
    assert met["win_rate"] == 0.5
    assert met["profit_factor"] == pytest.approx(0.12 / 0.06)
