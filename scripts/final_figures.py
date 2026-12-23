
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  
import numpy as np  
import pandas as pd  

from beyondalgo.config import PROJECT_ROOT  

STRATS = ["bollinger", "macd", "tsmom", "ema"]
SNAME = {"bollinger": "Bollinger MR", "macd": "MACD", "tsmom": "TSMOM", "ema": "EMA cross"}
SERIES = [("baseline", "Textbook baseline", "#52514e", "D"),
          ("adjusted", "Adjusted baseline (x24)", "#1baf7a", "^"),
          ("random", "Random Search", "#2a78d6", "o"),
          ("bayes", "TPE", "#eb6834", "s"),
          ("cmaes", "CMA-ES", "#6250d6", "v")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", default="paper_final")
    args = ap.parse_args()
    rv = PROJECT_ROOT / "results" / "analysis" / "revision"
    pairs = pd.read_csv(rv / "benchmark_pairs_sharpe.csv")
    bh = pd.read_csv(rv / "buy_and_hold.csv").set_index("asset")["bh_sharpe_hourly"]
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df",
                         "grid.linewidth": 0.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.1, 2.5))
    x = np.arange(len(STRATS))
    width = 0.13
    for i, (col, label, colour, marker) in enumerate(SERIES):
        dx = (i - (len(SERIES) - 1) / 2) * width
        mean = [pairs[pairs.strategy == s][col].mean() for s in STRATS]
        q1 = [pairs[pairs.strategy == s][col].quantile(0.25) for s in STRATS]
        q3 = [pairs[pairs.strategy == s][col].quantile(0.75) for s in STRATS]
        ax.vlines(x + dx, q1, q3, color=colour, lw=1.4, alpha=0.75)
        ax.scatter(x + dx, mean, color=colour, marker=marker, s=26, zorder=3, edgecolor="white",
                   linewidth=0.5, label=label)
    ax.axhline(bh.mean(), color="#0b0b0b", lw=0.9, ls="--", label=f"Buy-and-hold (mean {bh.mean():.2f})")
    ax.axhline(0, color="#8a8984", lw=0.6)
    ax.set_xticks(x, [SNAME[s] for s in STRATS])
    ax.set_ylabel("OOS Sharpe ratio")
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7)
    out = PROJECT_ROOT / args.paper_dir / "figures" / "fig_summary.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")

    pf = pd.read_csv(rv / "tsmom_per_fold.csv")
    pf = pf[pf.method == "random"].sort_values("fold")
    folds = pf.fold.to_numpy()
    labels = [f"{20 + f // 4}Q{f % 4 + 1}" for f in folds]
    fig, ax1 = plt.subplots(figsize=(3.5, 2.3))
    ax1.bar(folds - 0.2, 100 * pf.base_return, width=0.4, color="#52514e", label="Baseline return")
    ax1.bar(folds + 0.2, 100 * pf.oos_return, width=0.4, color="#2a78d6", label="RS return")
    ax1.set_ylabel("Quarter OOS return (%)")
    ax1.set_xticks(folds[::2], labels[::2], rotation=90)
    ax2 = ax1.twinx()
    ax2.plot(folds, pf.lookback_median, color="#eb6834", marker="o", ms=2.5, lw=1, label="RS lookback (h)")
    ax2.axhline(720, color="#eb6834", ls=":", lw=0.8)
    ax2.set_yscale("log")
    ax2.set_yticks([100, 300, 720, 1000], ["100", "300", "720", "1000"])
    ax2.minorticks_off()
    ax2.set_ylabel("Selected lookback (h)")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3, frameon=False,
               fontsize=6.5)
    out = PROJECT_ROOT / args.paper_dir / "figures" / "fig_tsmom.pdf"
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
