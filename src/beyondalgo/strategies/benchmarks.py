
from __future__ import annotations

import itertools
import math

from beyondalgo.strategies.base import Params, ParamSpec, Strategy
from beyondalgo.strategies.rules import (BollingerMeanReversion, EMACrossover, MACDTrend, TimeSeriesMomentum,
                                         get_strategy)

WARMUP_HOURLY = 2160


class AdjustedBollinger(BollingerMeanReversion):
    space = (ParamSpec("window", 2, WARMUP_HOURLY, "int"), ParamSpec("k", 0.1, 10.0, "float"))
    _baseline = {"window": 20 * 24, "k": 2.0}
    max_lookback = WARMUP_HOURLY


class AdjustedMACD(MACDTrend):
    space = (ParamSpec("fast", 2, WARMUP_HOURLY, "int"), ParamSpec("slow", 2, WARMUP_HOURLY, "int"),
             ParamSpec("signal", 2, WARMUP_HOURLY, "int"))
    _baseline = {"fast": 12 * 24, "slow": 26 * 24, "signal": 9 * 24}
    max_lookback = WARMUP_HOURLY


class AdjustedTSMOM(TimeSeriesMomentum):
    _baseline = {"lookback": 30 * 24, "threshold": 0.0}


class AdjustedEMA(EMACrossover):
    space = (ParamSpec("fast", 2, WARMUP_HOURLY, "int"), ParamSpec("slow", 2, WARMUP_HOURLY, "int"))
    _baseline = {"fast": 20 * 24, "slow": 50 * 24}
    max_lookback = WARMUP_HOURLY


ADJUSTED: dict[str, Strategy] = {s.name: s for s in (AdjustedBollinger(), AdjustedMACD(), AdjustedTSMOM(),
                                                       AdjustedEMA())}

GRIDS: dict[str, dict[str, tuple]] = {
    "bollinger": {"window": (20, 50, 100), "k": (1.5, 2.0, 2.5, 3.0)},
    "macd": {"fast": (6, 12, 18), "slow": (26, 40, 60), "signal": (5, 9)},
    "tsmom": {"lookback": (24, 72, 168, 360, 720, 1440, 2160), "threshold": (0.0, 0.05)},
    "ema": {"fast": (10, 25, 50, 100), "slow": (150, 200, 300, 400)},
}

FIXED_BENCHMARKS = ("baseline", "adjusted", "center")
BENCHMARKS = FIXED_BENCHMARKS + ("grid",)


def center_params(strategy: Strategy) -> dict[str, float]:
    out: dict[str, float] = {}
    for p in strategy.space:
        mid = math.sqrt(p.low * p.high) if p.log else (p.low + p.high) / 2
        out[p.name] = int(math.floor(mid)) if p.kind == "int" else float(mid)
    return out


def grid_points(name: str) -> list[dict[str, float]]:
    g = GRIDS[name]
    keys = list(g)
    return [dict(zip(keys, values)) for values in itertools.product(*(g[k] for k in keys))]


def benchmark(name: str, method: str, bar: str = "1h") -> tuple[Strategy, Params | None]:
    if method == "baseline":
        s = get_strategy(name, bar)
        return s, dict(s.baseline)
    if bar != "1h":
        raise ValueError(f"benchmark {method!r} is defined for hourly bars only")
    if method == "adjusted":
        s = ADJUSTED[name]
        return s, dict(s.baseline)
    if method == "center":
        s = get_strategy(name, bar)
        return s, center_params(s)
    if method == "grid":
        return get_strategy(name, bar), None
    raise ValueError(f"unknown benchmark {method!r}")
