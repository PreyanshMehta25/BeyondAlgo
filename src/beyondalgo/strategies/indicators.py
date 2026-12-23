
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def sma(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(x.size, np.nan)
    if n <= 0 or n > x.size:
        return out
    s = 0.0
    for i in range(x.size):
        s += x[i]
        if i >= n:
            s -= x[i - n]
        if i >= n - 1:
            out[i] = s / n
    return out


@njit(cache=True)
def rolling_std(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(x.size, np.nan)
    if n <= 0 or n > x.size:
        return out
    m = sma(x, n)
    for i in range(n - 1, x.size):
        acc = 0.0
        mu = m[i]
        for j in range(i - n + 1, i + 1):
            d = x[j] - mu
            acc += d * d
        out[i] = np.sqrt(acc / n)
    return out


@njit(cache=True)
def ema(x: np.ndarray, span: int) -> np.ndarray:
    out = np.full(x.size, np.nan)
    alpha = 2.0 / (span + 1.0)
    started = False
    count = 0
    e = 0.0
    for i in range(x.size):
        v = x[i]
        if np.isnan(v):
            if started:
                out[i] = e if count >= span else np.nan
            continue
        if not started:
            e = v
            started = True
        else:
            e = alpha * v + (1.0 - alpha) * e
        count += 1
        if count >= span:
            out[i] = e
    return out


@njit(cache=True)
def pct_change(x: np.ndarray, lag: int) -> np.ndarray:
    out = np.full(x.size, np.nan)
    for i in range(lag, x.size):
        out[i] = x[i] / x[i - lag] - 1.0
    return out
