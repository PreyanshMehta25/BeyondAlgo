
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Mapping

import numpy as np

from beyondalgo.strategies import indicators as ind

Params = Mapping[str, float]


@dataclass(frozen=True)
class ParamSpec:

    name: str
    low: float
    high: float
    kind: str
    log: bool = False

    def __post_init__(self) -> None:
        if self.kind not in ("int", "float"):
            raise ValueError(f"{self.name}: kind must be int or float")
        if not self.low < self.high:
            raise ValueError(f"{self.name}: low must be < high")
        if self.log and self.low <= 0:
            raise ValueError(f"{self.name}: log scale needs positive bounds")

    def contains(self, value: float) -> bool:
        if self.kind == "int" and float(value) != int(value):
            return False
        return self.low <= value <= self.high


class IndicatorCache:

    def __init__(self, close: np.ndarray, max_entries: int = 256) -> None:
        self.close = np.ascontiguousarray(close, dtype=np.float64)
        self._memo: dict[tuple, np.ndarray] = {}
        self._max = max_entries

    def get(self, key: tuple, fn: Callable[[], np.ndarray]) -> np.ndarray:
        arr = self._memo.get(key)
        if arr is None:
            if len(self._memo) >= self._max:
                self._memo.clear()
            arr = fn()
            self._memo[key] = arr
        return arr

    def sma(self, n: int) -> np.ndarray:
        return self.get(("sma", n), lambda: ind.sma(self.close, n))

    def std(self, n: int) -> np.ndarray:
        return self.get(("std", n), lambda: ind.rolling_std(self.close, n))

    def ema(self, span: int) -> np.ndarray:
        return self.get(("ema", span), lambda: ind.ema(self.close, span))

    def roc(self, lag: int) -> np.ndarray:
        return self.get(("roc", lag), lambda: ind.pct_change(self.close, lag))


class Strategy(ABC):

    name: str
    description: str
    assumptions: tuple[str, ...]
    space: tuple[ParamSpec, ...]
    _baseline: Mapping[str, float]
    max_lookback: int

    @property
    def baseline(self) -> Mapping[str, float]:
        return MappingProxyType(dict(self._baseline))

    def validate_params(self, params: Params) -> dict[str, float]:
        names = {p.name for p in self.space}
        if set(params) != names:
            raise ValueError(f"{self.name}: expected parameters {sorted(names)}, got {sorted(params)}")
        out: dict[str, float] = {}
        for p in self.space:
            v = params[p.name]
            if not p.contains(v):
                raise ValueError(f"{self.name}: {p.name}={v} outside [{p.low}, {p.high}] ({p.kind})")
            out[p.name] = int(v) if p.kind == "int" else float(v)
        return out

    @abstractmethod
    def desired_positions(self, cache: IndicatorCache, params: Params, start: int, end: int) -> np.ndarray:
        pass
