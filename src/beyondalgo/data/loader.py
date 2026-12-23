
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
_FILE_RE = re.compile(
    r"OHLCV_(?P<exchange>[A-Za-z]+)_(?P<base>[A-Z0-9]+)-(?P<quote>[A-Z]+)_"
    r"D(?P<start>\d{8}T\d{6})UTC-D(?P<end>\d{8}T\d{6})UTC_(?P<freq>\w+)\.csv$"
)


@dataclass(frozen=True)
class RawFileInfo:
    path: Path
    exchange: str
    base: str
    quote: str
    start: pd.Timestamp
    end: pd.Timestamp
    freq: str


def parse_filename(path: str | Path) -> RawFileInfo:
    path = Path(path)
    m = _FILE_RE.match(path.name)
    if m is None:
        raise ValueError(f"unrecognised raw file name: {path.name}")
    return RawFileInfo(
        path=path,
        exchange=m["exchange"],
        base=m["base"],
        quote=m["quote"],
        start=pd.Timestamp(m["start"], tz="UTC"),
        end=pd.Timestamp(m["end"], tz="UTC"),
        freq=m["freq"],
    )


def find_raw_file(raw_dir: str | Path, base: str, quote: str = "USDT", exchange: str = "Binance") -> RawFileInfo:
    matches = [
        info
        for p in Path(raw_dir).glob("OHLCV_*.csv")
        if (info := parse_filename(p)).base == base and info.quote == quote and info.exchange == exchange
    ]
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one raw file for {exchange} {base}-{quote}, found {len(matches)}")
    return matches[0]


def load_raw_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        dtype={"timestamp": "int64", **{c: "float64" for c in OHLCV_COLUMNS}},
        engine="pyarrow",
    )
    missing = set(["timestamp", *OHLCV_COLUMNS]) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df.index = pd.to_datetime(df.pop("timestamp"), unit="s", utc=True)
    df.index.name = "timestamp"
    return df[OHLCV_COLUMNS]
