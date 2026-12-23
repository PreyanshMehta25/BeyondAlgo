from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyondalgo.data.loader import load_raw_csv, parse_filename
from beyondalgo.data.provenance import sha256_file, sha256_frame
from beyondalgo.data.resample import resample_ohlcv
from beyondalgo.data.validation import validate_and_clean


def _minutes(n: int, start: str = "2021-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq="1min", tz="UTC", name="timestamp")
    p = np.linspace(100, 110, n)
    return pd.DataFrame({"open": p, "high": p + 1, "low": p - 1, "close": p + 0.5, "volume": 1.0}, index=idx)


def test_parse_filename():
    info = parse_filename("OHLCV_Binance_BTC-USDT_D20170817T040000UTC-D20240404T115959UTC_1min.csv")
    assert info.base == "BTC" and info.quote == "USDT" and info.exchange == "Binance"
    assert info.start == pd.Timestamp("2017-08-17 04:00", tz="UTC")
    with pytest.raises(ValueError):
        parse_filename("prices.csv")


def test_load_raw_csv_roundtrip(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("timestamp,open,high,low,close,volume\n1609459200,1,2,0.5,1.5,10\n1609459260,1.5,2,1,1.2,3\n")
    df = load_raw_csv(p)
    assert df.index[0] == pd.Timestamp("2021-01-01", tz="UTC")
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]


def test_validation_detects_duplicates_and_bad_rows():
    df = _minutes(10)
    df = pd.concat([df, df.iloc[[3]]])
    conflict = df.iloc[[5]].copy(); conflict["close"] += 1
    df = pd.concat([df, conflict])
    df.iloc[7, df.columns.get_loc("volume")] = -1
    df.iloc[8, df.columns.get_loc("high")] = 0.0
    df = df.sample(frac=1, random_state=0)
    start, end = pd.Timestamp("2021-01-01", tz="UTC"), pd.Timestamp("2021-01-01 00:12", tz="UTC")
    clean, rep = validate_and_clean(df, start, end)
    assert rep.n_duplicate_timestamps == 2
    assert rep.n_conflicting_duplicates == 1
    assert rep.n_unsorted > 0
    assert rep.n_negative_volume == 1
    assert rep.n_ohlc_inconsistent == 1
    assert clean.index.is_monotonic_increasing and not clean.index.has_duplicates
    assert (clean["high"] >= clean[["open", "close"]].max(axis=1)).all()
    assert rep.expected_minutes == 12 and rep.missing_minutes == 12 - len(clean)


def test_resample_hourly_aggregation_and_gap_fill():
    df = _minutes(180)
    df = df.drop(df.index[60:120])
    start = pd.Timestamp("2021-01-01", tz="UTC")
    bars = resample_ohlcv(df, "1h", start, start + pd.Timedelta(hours=3))
    assert len(bars) == 3
    h0 = df.iloc[:60]
    assert bars["open"].iloc[0] == h0["open"].iloc[0]
    assert bars["close"].iloc[0] == h0["close"].iloc[-1]
    assert bars["high"].iloc[0] == h0["high"].max() and bars["low"].iloc[0] == h0["low"].min()
    assert bars["volume"].iloc[0] == 60
    assert bars["filled"].tolist() == [0, 1, 0]
    assert bars["close"].iloc[1] == bars["close"].iloc[0] == bars["open"].iloc[1]
    assert bars["volume"].iloc[1] == 0
    assert bars["n_minutes"].tolist() == [60, 0, 60]


def test_resample_bar_contains_only_its_own_minutes():
    df = _minutes(120)
    start = pd.Timestamp("2021-01-01", tz="UTC")
    bars = resample_ohlcv(df, "1h", start, start + pd.Timedelta(hours=2))
    assert bars["close"].iloc[0] == df["close"].iloc[59]


def test_frame_hash_stable_and_sensitive(tmp_path):
    df = _minutes(50)
    h1 = sha256_frame(df)
    assert h1 == sha256_frame(df.copy())
    df2 = df.copy(); df2.iloc[10, 0] += 1e-9
    assert sha256_frame(df2) != h1
    p = tmp_path / "a.bin"; p.write_bytes(b"abc")
    assert sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_processed_data_manifest_matches(cfg):
    from beyondalgo.data.pipeline import load_bars, load_manifest
    man = load_manifest(cfg.data)
    assert set(man["assets"]) == set(cfg.data.assets)
    lengths = set()
    for a in cfg.data.assets:
        bars = load_bars(cfg.data, a, verify=True)
        assert bars.index[0] == cfg.data.start_ts and bars.index[-1] < cfg.data.end_ts
        assert bars.index.freq is None or bars.index.freqstr in ("h", "H")
        assert not bars[["open", "high", "low", "close"]].isna().any().any()
        lengths.add(len(bars))
    assert len(lengths) == 1, "all assets must share the identical bar grid"
