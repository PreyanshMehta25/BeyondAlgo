
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class ValidationReport:
    n_rows_raw: int
    n_duplicate_timestamps: int
    n_conflicting_duplicates: int
    n_unsorted: int
    n_misaligned_timestamps: int
    n_nan_rows: int
    n_nonpositive_price: int
    n_negative_volume: int
    n_ohlc_inconsistent: int
    n_rows_clean: int
    expected_minutes: int
    missing_minutes: int
    missing_fraction: float
    longest_gap_minutes: int
    first_timestamp: str
    last_timestamp: str

    def to_dict(self) -> dict:
        return asdict(self)


def validate_and_clean(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, ValidationReport]:
    df = df.loc[(df.index >= start) & (df.index < end)]
    n_raw = len(df)
    n_unsorted = int((np.diff(df.index.asi8) < 0).sum())
    df = df.sort_index(kind="stable")

    dup_mask = df.index.duplicated(keep=False)
    n_dup = int(df.index.duplicated(keep="first").sum())
    n_conflict = 0
    if n_dup:
        dups = df[dup_mask]
        n_conflict = int((dups.groupby(level=0).nunique(dropna=False).max(axis=1) > 1).sum())
        df = df[~df.index.duplicated(keep="first")]

    misaligned = int((df.index.asi8 % 60_000_000_000 != 0).sum())
    nan_mask = df.isna().any(axis=1)
    price = df[["open", "high", "low", "close"]]
    nonpos = (price <= 0).any(axis=1) & ~nan_mask
    negvol = (df["volume"] < 0) & ~nan_mask
    bad = nan_mask | nonpos | negvol
    df = df[~bad].copy()

    hi_env = df[["open", "close"]].max(axis=1)
    lo_env = df[["open", "close"]].min(axis=1)
    incons = (df["high"] < hi_env) | (df["low"] > lo_env) | (df["high"] < df["low"])
    df["high"] = np.maximum(df["high"], hi_env)
    df["low"] = np.minimum(df["low"], lo_env)

    expected = int((end - start) / pd.Timedelta(minutes=1))
    if len(df):
        minutes = df.index.asi8 // 60_000_000_000
        bounds = np.concatenate([[start.value // 60_000_000_000 - 1], minutes, [end.value // 60_000_000_000]])
        gaps = np.diff(bounds) - 1
        longest = int(gaps.max())
    else:
        longest = expected
    report = ValidationReport(
        n_rows_raw=n_raw,
        n_duplicate_timestamps=n_dup,
        n_conflicting_duplicates=n_conflict,
        n_unsorted=n_unsorted,
        n_misaligned_timestamps=misaligned,
        n_nan_rows=int(nan_mask.sum()),
        n_nonpositive_price=int(nonpos.sum()),
        n_negative_volume=int(negvol.sum()),
        n_ohlc_inconsistent=int(incons.sum()),
        n_rows_clean=len(df),
        expected_minutes=expected,
        missing_minutes=expected - len(df),
        missing_fraction=(expected - len(df)) / expected,
        longest_gap_minutes=longest,
        first_timestamp=str(df.index[0]) if len(df) else "",
        last_timestamp=str(df.index[-1]) if len(df) else "",
    )
    return df, report
