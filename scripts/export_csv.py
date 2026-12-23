
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from beyondalgo.config import PROJECT_ROOT

TABLES = ("trades", "oos_metrics", "selections", "oos_daily", "trials")


def _to_csv(df: pd.DataFrame, path) -> None:
    df = df.copy()
    for c in df.columns:
        if isinstance(df[c].dtype, pd.DatetimeTZDtype):
            df[c] = df[c].dt.strftime("%Y-%m-%d %H:%M UTC")
    if "method" in df.columns:
        df["method"] = df["method"].map({"baseline": "baseline", "random": "random_search",
                                         "bayes": "bayesian_opt"}).fillna(df["method"])
    df.to_csv(path, index=False, float_format="%.8g")


def trade_summary(trades: pd.DataFrame, asset: str) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        r = g["net_return"].to_numpy()
        return pd.Series({
            "n_trades": len(r),
            "win_rate": float(np.mean(r > 0)) if len(r) else np.nan,
            "avg_net_return_per_trade": float(r.mean()) if len(r) else np.nan,
            "best_trade": float(r.max()) if len(r) else np.nan,
            "worst_trade": float(r.min()) if len(r) else np.nan,
            "compounded_net_return": float(np.prod(1 + r) - 1) if len(r) else 0.0,
        })

    per_run = trades.groupby(["method", "seed"]).apply(agg, include_groups=False).reset_index()
    out = per_run.groupby("method").agg(
        runs=("seed", "nunique"), n_trades_per_run=("n_trades", "mean"), win_rate=("win_rate", "mean"),
        avg_net_return_per_trade=("avg_net_return_per_trade", "mean"), best_trade=("best_trade", "max"),
        worst_trade=("worst_trade", "min"), compounded_net_return_mean=("compounded_net_return", "mean"),
        compounded_net_return_median=("compounded_net_return", "median")).reset_index()
    out.insert(0, "asset", asset)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    run = PROJECT_ROOT / args.run_dir
    dest_root = PROJECT_ROOT / "results" / "exports" / run.name
    summaries: dict[str, list[pd.DataFrame]] = {}
    for d in sorted((run / "experiments").iterdir()):
        strategy, asset = d.name.split("_", 1)
        dest = dest_root / strategy
        dest.mkdir(parents=True, exist_ok=True)
        for t in TABLES:
            df = pd.read_parquet(d / f"{t}.parquet")
            _to_csv(df, dest / f"{t}_{asset}.csv")
            if t == "trades":
                summaries.setdefault(strategy, []).append(trade_summary(df, asset))
        print(f"exported {d.name}")
    for strategy, parts in summaries.items():
        _to_csv(pd.concat(parts, ignore_index=True), dest_root / strategy / "trade_summary.csv")
    print(f"written to {dest_root}")


if __name__ == "__main__":
    main()
