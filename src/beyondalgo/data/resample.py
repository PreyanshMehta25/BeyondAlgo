
from __future__ import annotations

import pandas as pd


def resample_ohlcv(df: pd.DataFrame, rule: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    agg = df.resample(rule, closed="left", label="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    counts = df["close"].resample(rule, closed="left", label="left").count()
    grid = pd.date_range(start, end, freq=rule, inclusive="left", tz="UTC", name="timestamp")
    agg = agg.reindex(grid)
    counts = counts.reindex(grid).fillna(0).astype("int64")
    filled = agg["close"].isna()
    if filled.iloc[0]:
        raise ValueError("first bar of the grid has no data; choose a later start")
    prev_close = agg["close"].ffill()
    for col in ("open", "high", "low", "close"):
        agg[col] = agg[col].fillna(prev_close)
    agg["volume"] = agg["volume"].fillna(0.0)
    agg["n_minutes"] = counts
    agg["filled"] = filled.astype("int8")
    return agg
