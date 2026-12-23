
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def simulate(open_: np.ndarray, end_price: np.ndarray, desired: np.ndarray, start: int, end: int, cost: float):
    n = end - start
    ret = np.zeros(n)
    hold = np.zeros(n, dtype=np.int8)
    traded = np.zeros(n)
    prev = 0
    for i in range(n):
        t = start + i
        h = 0 if i == 0 else desired[i - 1]
        dh = abs(h - prev)
        growth = 1.0 - cost * dh
        if h != 0:
            growth *= end_price[t] / open_[t]
        tr = float(dh)
        if i == n - 1 and h != 0:
            growth *= 1.0 - cost
            tr += 1.0
        ret[i] = growth - 1.0
        hold[i] = h
        traded[i] = tr
        prev = h
    return ret, hold, traded


@njit(cache=True)
def sharpe_of(ret: np.ndarray, periods_per_year: float) -> float:
    n = ret.size
    if n < 2:
        return 0.0
    mu = 0.0
    for x in ret:
        mu += x
    mu /= n
    var = 0.0
    for x in ret:
        var += (x - mu) * (x - mu)
    var /= n - 1
    if var <= 1e-30:
        return 0.0
    return mu / np.sqrt(var) * np.sqrt(periods_per_year)


def end_prices(open_: np.ndarray, close: np.ndarray) -> np.ndarray:
    out = np.empty_like(open_)
    out[:-1] = open_[1:]
    out[-1] = close[-1]
    return out


@dataclass
class WindowResult:
    returns: np.ndarray
    holdings: np.ndarray
    traded: np.ndarray
    index: pd.DatetimeIndex


class Market:

    def __init__(self, bars: pd.DataFrame) -> None:
        if not bars.index.is_monotonic_increasing or bars.index.has_duplicates:
            raise ValueError("bars must have a strictly increasing index")
        self.index = bars.index
        self.open = np.ascontiguousarray(bars["open"].to_numpy(np.float64))
        self.close = np.ascontiguousarray(bars["close"].to_numpy(np.float64))
        self.end_price = end_prices(self.open, self.close)
        if not (np.isfinite(self.open).all() and np.isfinite(self.close).all()):
            raise ValueError("bars contain non-finite prices")

    def __len__(self) -> int:
        return len(self.index)

    def run(self, desired: np.ndarray, start: int, end: int, cost: float) -> WindowResult:
        if desired.shape != (end - start,):
            raise ValueError("desired positions must cover exactly the window")
        if not (0 <= start < end <= len(self)):
            raise ValueError("window out of range")
        if not np.isin(desired, (0, 1)).all():
            raise ValueError("long/flat engine accepts positions in {0, 1} only")
        r, h, tr = simulate(self.open, self.end_price, desired.astype(np.int8), start, end, cost)
        return WindowResult(r, h, tr, self.index[start:end])


def trade_log(res: WindowResult, market: Market, start: int) -> pd.DataFrame:
    h = res.holdings.astype(np.int64)
    n = h.size
    rows = []
    i = 0
    while i < n:
        if h[i] == 1:
            j = i
            while j + 1 < n and h[j + 1] == 1:
                j += 1
            t0, t1 = start + i, start + j
            gross = market.end_price[t1] / market.open[t0] - 1.0
            last = j + 2 if j + 1 < n else j + 1
            net = float(np.prod(1.0 + res.returns[i:last]) - 1.0)
            exit_time = market.index[t1 + 1] if t1 + 1 < len(market) else market.index[t1] + (market.index[1] - market.index[0])
            rows.append({
                "entry_time": market.index[t0], "exit_time": exit_time,
                "entry_price": market.open[t0], "exit_price": market.end_price[t1],
                "bars_held": j - i + 1, "gross_return": gross, "net_return": net,
            })
            i = j + 1
        else:
            i += 1
    return pd.DataFrame(rows, columns=["entry_time", "exit_time", "entry_price", "exit_price",
                                       "bars_held", "gross_return", "net_return"])
