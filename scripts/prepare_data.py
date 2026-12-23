
from __future__ import annotations

import argparse

from beyondalgo.config import load_config
from beyondalgo.data.pipeline import prepare_all
from beyondalgo.logging_utils import setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment_main.yaml")
    args = ap.parse_args()
    setup_logging("results/logs/prepare_data.jsonl")
    cfg = load_config(args.config)
    manifest = prepare_all(cfg.data)
    for a, e in manifest["assets"].items():
        v = e["validation"]
        print(f"{a:5s} bars={e['n_bars']} filled={e['n_filled_bars']} partial={e['n_partial_bars']} "
              f"dup={v['n_duplicate_timestamps']} missing_min={v['missing_minutes']} "
              f"({100 * v['missing_fraction']:.3f}%) longest_gap={v['longest_gap_minutes']}min "
              f"ohlc_fix={v['n_ohlc_inconsistent']}")


if __name__ == "__main__":
    main()
