
from __future__ import annotations

import argparse
import json
import platform
import sys

import pandas as pd

from beyondalgo.config import PROJECT_ROOT, load_config
from beyondalgo.experiments.tasks import Task, run_task

KEYS = ["method", "seed"]


def frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if list(a.columns) != list(b.columns):
        return False
    a = a.sort_values(list(a.columns)).reset_index(drop=True)
    b = b.sort_values(list(b.columns)).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        return True
    except AssertionError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--random", type=int, default=0,
                    help="instead of the fixed list, re-execute N tasks drawn at random (seeded) from the campaign")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    run = PROJECT_ROOT / args.run_dir
    cfg = load_config(run / "config_snapshot.yaml")
    out: dict = {}

    passed = []
    final, part = run / "experiments" / "bollinger_VET", run / "interrupted" / "bollinger_VET"
    if part.exists():
        out["bollinger_VET_rerun_matches_interrupted"] = {
            t: frames_equal(pd.read_parquet(final / f"{t}.parquet"), pd.read_parquet(part / f"{t}.parquet"))
            for t in ("trials", "selections", "oos_metrics", "oos_daily", "trades")}
        passed.append(all(out["bollinger_VET_rerun_matches_interrupted"].values()))

    inc = run / "interrupted" / "macd_BTC_20261103T131206Z"
    if inc.exists():
        fin = run / "experiments" / "macd_BTC"
        a, b = pd.read_parquet(inc / "oos_metrics.parquet"), pd.read_parquet(fin / "oos_metrics.parquet")
        merged = a.merge(b, on=["method", "seed", "budget"], suffixes=("_a", "_b"))
        out["macd_BTC_partial_vs_final"] = {"common_rows": len(merged), "partial_rows": len(a),
                                            "sharpe_identical": bool((merged.sharpe_a == merged.sharpe_b).all())}
        passed.append(out["macd_BTC_partial_vs_final"]["sharpe_identical"])

    reruns = [Task("bollinger", "BTC", "bayes", 5), Task("bollinger", "XRP", "random", 17),
              Task("macd", "ETH", "bayes", 2), Task("ema", "TRX", "random", 29), Task("tsmom", "LTC", "baseline", -1)]
    if args.random:
        import numpy as np
        from beyondalgo.experiments.campaign import make_tasks
        universe = make_tasks(cfg, [(s, a) for s in cfg.strategies for a in cfg.data.assets])
        pick = np.random.default_rng(args.seed).choice(len(universe), size=args.random, replace=False)
        reruns = [universe[i] for i in sorted(pick)]
        out = {"selection": {"method": "uniform without replacement over all planned tasks",
                             "rng_seed": args.seed, "population": len(universe), "n": args.random},
               "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                               "numpy": np.__version__, "pandas": pd.__version__},
               "comparison": "exact equality of every value of the selections, oos_metrics, oos_daily, trades and "
                             "trials tables of each task (rows in canonical order), no tolerance"}
        passed = []
    checks = []
    for t in reruns:
        new = run_task(cfg, t)
        d = run / "experiments" / t.experiment
        res = {"task": t.__dict__}
        for name in ("selections", "oos_metrics", "oos_daily", "trades", "trials"):
            stored = pd.read_parquet(d / f"{name}.parquet")
            stored = stored[(stored.method == t.method) & (stored.seed == t.seed)]
            res[name] = frames_equal(stored, new[name]) if len(new[name]) or len(stored) else True
        checks.append(res)
    out["task_reruns"] = checks
    passed.append(all(all(v for k, v in c.items() if k != "task") for c in checks))
    out["all_passed"] = all(passed)
    name = f"reproducibility_random{args.random}_seed{args.seed}.json" if args.random else "reproducibility.json"
    dest = PROJECT_ROOT / "results" / "analysis" / run.name / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
