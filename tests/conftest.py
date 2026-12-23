from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyondalgo.config import PROJECT_ROOT, load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config(PROJECT_ROOT / "configs" / "experiment_main.yaml")


def make_bars(close: np.ndarray, start: str = "2020-01-01", freq: str = "1h", open_: np.ndarray | None = None) -> pd.DataFrame:
    close = np.asarray(close, dtype=float)
    if open_ is None:
        open_ = np.concatenate([[close[0]], close[:-1]])
    idx = pd.date_range(start, periods=close.size, freq=freq, tz="UTC", name="timestamp")
    hi = np.maximum(open_, close) * 1.001
    lo = np.minimum(open_, close) * 0.999
    return pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close, "volume": 1.0}, index=idx)


@pytest.fixture
def random_walk_bars():
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 6000)))
    return make_bars(close)
