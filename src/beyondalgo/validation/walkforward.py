
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from beyondalgo.config import WalkForwardConfig


@dataclass(frozen=True)
class Fold:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_slice: tuple[int, int]
    test_slice: tuple[int, int]

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("train_start", "train_end", "test_start", "test_end"):
            d[k] = str(d[k])
        return d


def make_folds(cfg: WalkForwardConfig, index: pd.DatetimeIndex, max_lookback: int = 0) -> list[Fold]:
    if cfg.scheme != "rolling":
        raise ValueError("only the rolling scheme is implemented")
    folds: list[Fold] = []
    test_start = pd.Timestamp(cfg.first_train_start) + pd.DateOffset(months=cfg.train_months)
    last = pd.Timestamp(cfg.last_test_end)
    k = 0
    while True:
        test_end = test_start + pd.DateOffset(months=cfg.test_months)
        if test_end > last:
            break
        train_start = test_start - pd.DateOffset(months=cfg.train_months)
        tr = (int(index.searchsorted(train_start)), int(index.searchsorted(test_start)))
        te = (int(index.searchsorted(test_start)), int(index.searchsorted(test_end)))
        if index[tr[0]] != train_start or te[1] > len(index) or (te[1] < len(index) and index[te[1]] != test_end):
            raise ValueError(f"fold {k}: boundaries not on the bar grid")
        if tr[0] < max_lookback:
            raise ValueError(f"fold {k}: only {tr[0]} warm-up bars, need {max_lookback}")
        folds.append(Fold(k, train_start, test_start, test_start, test_end, tr, te))
        k += 1
        test_start = test_start + pd.DateOffset(months=cfg.step_months)
    if not folds:
        raise ValueError("no complete fold fits in the configured period")
    return folds
