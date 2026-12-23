
from __future__ import annotations

import argparse

from beyondalgo.experiments.campaign import run_campaign
from beyondalgo.logging_utils import setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment_main.yaml")
    ap.add_argument("--resume", default=None, help="campaign id to resume (completed experiments are skipped)")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to strategy:asset pairs, e.g. ema:BTC")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    ap.add_argument("--plan-only", action="store_true",
                    help="create the campaign, write and anchor its planned-experiment manifest, run nothing")
    args = ap.parse_args()
    setup_logging("results/logs/campaign.jsonl")
    only = [tuple(x.split(":")) for x in args.only] if args.only else None
    run_dir = run_campaign(args.config, args.resume, args.allow_dirty, only, audit=not args.no_audit,
                           plan_only=args.plan_only)
    print(f"campaign directory: {run_dir}")


if __name__ == "__main__":
    main()
