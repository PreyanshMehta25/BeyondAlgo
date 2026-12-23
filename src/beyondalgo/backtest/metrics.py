
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def equity_curve(returns: np.ndarray, initial: float = 1.0) -> np.ndarray:
    return initial * np.cumprod(1.0 + np.asarray(returns, dtype=np.float64))


def max_drawdown(returns: np.ndarray) -> float:
    eq = np.concatenate([[1.0], equity_curve(returns)])
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1.0).min())


def sharpe(returns: np.ndarray, periods_per_year: float) -> float:
    r = np.asarray(returns, dtype=np.float64)
    if r.size < 2:
        return 0.0
    sd = r.std(ddof=1)
    if sd <= 1e-15:
        return 0.0
    return float(r.mean() / sd * math.sqrt(periods_per_year))


def sortino(returns: np.ndarray, periods_per_year: float) -> float:
    r = np.asarray(returns, dtype=np.float64)
    if r.size < 2:
        return 0.0
    dd = math.sqrt(float(np.mean(np.minimum(r, 0.0) ** 2)))
    if dd <= 1e-15:
        return 0.0
    return float(r.mean() / dd * math.sqrt(periods_per_year))


def compute_metrics(returns: np.ndarray, holdings: np.ndarray, traded: np.ndarray,
                    trades: pd.DataFrame | None, periods_per_year: float) -> dict[str, float]:
    r = np.asarray(returns, dtype=np.float64)
    n = r.size
    total = float(np.prod(1.0 + r) - 1.0)
    years = n / periods_per_year
    ann = float((1.0 + total) ** (1.0 / years) - 1.0) if years > 0 and total > -1.0 else -1.0
    vol = float(r.std(ddof=1) * math.sqrt(periods_per_year)) if n > 1 else 0.0
    mdd = max_drawdown(r)
    out = {
        "net_return": total,
        "annualized_return": ann,
        "volatility": vol,
        "sharpe": sharpe(r, periods_per_year),
        "sortino": sortino(r, periods_per_year),
        "max_drawdown": mdd,
        "calmar": float(ann / abs(mdd)) if mdd < 0 else float("nan"),
        "exposure": float(np.mean(holdings)) if n else 0.0,
        "turnover_per_year": float(np.sum(traded) / years) if years > 0 else 0.0,
        "n_bars": float(n),
    }
    if trades is not None:
        nt = len(trades)
        out["n_trades"] = float(nt)
        if nt:
            nr = trades["net_return"].to_numpy()
            gains, losses = nr[nr > 0].sum(), -nr[nr < 0].sum()
            out["win_rate"] = float(np.mean(nr > 0))
            out["profit_factor"] = float(gains / losses) if losses > 0 else float("inf") if gains > 0 else float("nan")
            out["avg_trade_return"] = float(nr.mean())
        else:
            out["win_rate"] = float("nan")
            out["profit_factor"] = float("nan")
            out["avg_trade_return"] = float("nan")
    return out
