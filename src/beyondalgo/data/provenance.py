
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

_CHUNK = 1 << 22


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_frame(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        h.update(np.ascontiguousarray(idx.asi8, dtype="<i8").tobytes())
    else:
        h.update(np.ascontiguousarray(np.asarray(idx), dtype="<i8").tobytes())
    for col in sorted(df.columns):
        h.update(col.encode())
        h.update(np.ascontiguousarray(df[col].to_numpy(dtype=np.float64), dtype="<f8").tobytes())
    return h.hexdigest()
