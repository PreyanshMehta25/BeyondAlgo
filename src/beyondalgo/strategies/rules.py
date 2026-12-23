
from __future__ import annotations

import numpy as np
from numba import njit

from beyondalgo.strategies.base import IndicatorCache, Params, ParamSpec, Strategy


@njit(cache=True)
def _bollinger_state(close, mid, lower, start, end):
    out = np.zeros(end - start, dtype=np.int8)
    pos = 0
    for t in range(start, end):
        m = mid[t]
        lo = lower[t]
        if np.isnan(m) or np.isnan(lo):
            pos = 0
        elif pos == 0 and close[t] < lo:
            pos = 1
        elif pos == 1 and close[t] >= m:
            pos = 0
        out[t - start] = pos
    return out


@njit(cache=True)
def _greater(a, b, start, end, threshold):
    out = np.zeros(end - start, dtype=np.int8)
    for t in range(start, end):
        x = a[t]
        y = b[t]
        if not (np.isnan(x) or np.isnan(y)) and x - y > threshold:
            out[t - start] = 1
    return out


@njit(cache=True)
def _macd_lines(ema_fast, ema_slow, signal_span):
    macd = ema_fast - ema_slow
    n = macd.size
    sig = np.full(n, np.nan)
    alpha = 2.0 / (signal_span + 1.0)
    count = 0
    e = 0.0
    for i in range(n):
        v = macd[i]
        if np.isnan(v):
            continue
        if count == 0:
            e = v
        else:
            e = alpha * v + (1.0 - alpha) * e
        count += 1
        if count >= signal_span:
            sig[i] = e
    return macd, sig


class BollingerMeanReversion(Strategy):
    name = "bollinger"
    description = ("Enter long when the close falls below the lower Bollinger band "
                   "(SMA_n - k * sigma_n); exit when the close reverts to or above the middle band SMA_n.")
    assumptions = (
        "sigma_n is the population standard deviation of the last n closes",
        "a single long position at a time; no pyramiding, no stop-loss",
    )
    space = (ParamSpec("window", 10, 100, "int"), ParamSpec("k", 1.0, 3.5, "float"))
    _baseline = {"window": 20, "k": 2.0}
    max_lookback = 100

    def desired_positions(self, cache: IndicatorCache, params: Params, start: int, end: int) -> np.ndarray:
        p = self.validate_params(params)
        n, k = p["window"], p["k"]
        mid = cache.sma(n)
        lower = mid - k * cache.std(n)
        return _bollinger_state(cache.close, mid, lower, start, end)


class MACDTrend(Strategy):
    name = "macd"
    description = ("Long while the MACD line EMA_fast - EMA_slow is above its EMA_signal signal line; "
                   "flat otherwise.")
    assumptions = ("disjoint ranges guarantee fast < slow for every admissible parameter set",)
    space = (ParamSpec("fast", 4, 20, "int"), ParamSpec("slow", 21, 60, "int"), ParamSpec("signal", 3, 20, "int"))
    _baseline = {"fast": 12, "slow": 26, "signal": 9}
    max_lookback = 60 + 20

    def desired_positions(self, cache: IndicatorCache, params: Params, start: int, end: int) -> np.ndarray:
        p = self.validate_params(params)
        key = ("macd", p["fast"], p["slow"], p["signal"])
        lines = cache.get(key, lambda: np.stack(_macd_lines(cache.ema(p["fast"]), cache.ema(p["slow"]), p["signal"])))
        return _greater(lines[0], lines[1], start, end, 0.0)


class TimeSeriesMomentum(Strategy):
    name = "tsmom"
    description = ("Long while the trailing L-bar return close_t / close_{t-L} - 1 exceeds the threshold theta; "
                   "flat otherwise.")
    assumptions = ("lookback is sampled on a log scale because plausible horizons span two orders of magnitude",)
    space = (ParamSpec("lookback", 24, 2160, "int", log=True), ParamSpec("threshold", 0.0, 0.2, "float"))
    _baseline = {"lookback": 720, "threshold": 0.0}
    max_lookback = 2160

    def desired_positions(self, cache: IndicatorCache, params: Params, start: int, end: int) -> np.ndarray:
        p = self.validate_params(params)
        roc = cache.roc(p["lookback"])
        return _greater(roc, np.zeros_like(roc), start, end, p["threshold"])


class EMACrossover(Strategy):
    name = "ema"
    description = "Long while EMA_fast is above EMA_slow; flat otherwise."
    assumptions = ("disjoint ranges guarantee fast < slow for every admissible parameter set",)
    space = (ParamSpec("fast", 5, 100, "int"), ParamSpec("slow", 101, 400, "int"))
    _baseline = {"fast": 50, "slow": 200}
    max_lookback = 400

    def desired_positions(self, cache: IndicatorCache, params: Params, start: int, end: int) -> np.ndarray:
        p = self.validate_params(params)
        return _greater(cache.ema(p["fast"]), cache.ema(p["slow"]), start, end, 0.0)




class DailyBollinger(BollingerMeanReversion):
    space = (ParamSpec("window", 10, 90, "int"), ParamSpec("k", 1.0, 3.5, "float"))
    _baseline = {"window": 20, "k": 2.0}
    max_lookback = 90


class DailyMACD(MACDTrend):
    space = (ParamSpec("fast", 4, 20, "int"), ParamSpec("slow", 21, 60, "int"), ParamSpec("signal", 3, 20, "int"))
    _baseline = {"fast": 12, "slow": 26, "signal": 9}
    max_lookback = 60 + 20


class DailyTSMOM(TimeSeriesMomentum):
    space = (ParamSpec("lookback", 5, 90, "int", log=True), ParamSpec("threshold", 0.0, 0.2, "float"))
    _baseline = {"lookback": 30, "threshold": 0.0}
    max_lookback = 90


class DailyEMA(EMACrossover):
    space = (ParamSpec("fast", 5, 20, "int"), ParamSpec("slow", 21, 90, "int"))
    _baseline = {"fast": 20, "slow": 50}
    max_lookback = 90



EXPANDED_CAP = 2160


class ExpandedBollinger(BollingerMeanReversion):
    name = "bollingerx"
    space = (ParamSpec("window", 10, EXPANDED_CAP, "int", log=True), ParamSpec("k", 1.0, 3.5, "float"))
    max_lookback = EXPANDED_CAP


def _ordered(fast: int, slow: int) -> tuple[int, int]:
    return (fast, slow) if fast <= slow else (slow, fast)


class ExpandedMACD(MACDTrend):
    name = "macdx"
    assumptions = ("fast and slow ranges overlap: a pair is used in sorted order; fast == slow never trades",)
    space = (ParamSpec("fast", 4, 480, "int", log=True), ParamSpec("slow", 21, 1440, "int", log=True),
             ParamSpec("signal", 3, 480, "int", log=True))
    max_lookback = 1440 + 480

    def desired_positions(self, cache: IndicatorCache, params: Params, start: int, end: int) -> np.ndarray:
        p = self.validate_params(params)
        f, s = _ordered(p["fast"], p["slow"])
        if f == s:
            return np.zeros(end - start, dtype=np.int8)
        key = ("macd", f, s, p["signal"])
        lines = cache.get(key, lambda: np.stack(_macd_lines(cache.ema(f), cache.ema(s), p["signal"])))
        return _greater(lines[0], lines[1], start, end, 0.0)


class ExpandedEMA(EMACrossover):
    name = "emax"
    assumptions = ("fast and slow ranges overlap: a pair is used in sorted order; fast == slow never trades",)
    space = (ParamSpec("fast", 5, EXPANDED_CAP, "int", log=True), ParamSpec("slow", 101, EXPANDED_CAP, "int", log=True))
    max_lookback = EXPANDED_CAP

    def desired_positions(self, cache: IndicatorCache, params: Params, start: int, end: int) -> np.ndarray:
        p = self.validate_params(params)
        f, s = _ordered(p["fast"], p["slow"])
        if f == s:
            return np.zeros(end - start, dtype=np.int8)
        return _greater(cache.ema(f), cache.ema(s), start, end, 0.0)


STRATEGIES: dict[str, Strategy] = {
    s.name: s for s in (BollingerMeanReversion(), MACDTrend(), TimeSeriesMomentum(), EMACrossover())
}
DAILY_STRATEGIES: dict[str, Strategy] = {
    s.name: s for s in (DailyBollinger(), DailyMACD(), DailyTSMOM(), DailyEMA())
}
EXPANDED_STRATEGIES: dict[str, Strategy] = {s.name: s for s in (ExpandedBollinger(), ExpandedMACD(), ExpandedEMA())}
EXPANDED_OF = {"bollingerx": "bollinger", "macdx": "macd", "emax": "ema"}
_BY_BAR = {"1h": {**STRATEGIES, **EXPANDED_STRATEGIES}, "1D": DAILY_STRATEGIES}


def get_strategy(name: str, bar: str = "1h") -> Strategy:
    if bar not in _BY_BAR:
        raise KeyError(f"no strategy definitions for bar {bar!r}; available: {sorted(_BY_BAR)}")
    registry = _BY_BAR[bar]
    try:
        return registry[name]
    except KeyError as exc:
        raise KeyError(f"unknown strategy {name!r}; available: {sorted(registry)}") from exc
