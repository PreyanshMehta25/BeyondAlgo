
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from beyondalgo.audit.chain import AnchorClient, GanacheNode
from beyondalgo.audit.pipeline import AUDIT_DIRNAME, RECEIPT_FILE, experiment_id, verify_experiment
from beyondalgo.config import PROJECT_ROOT, load_config
from beyondalgo.experiments.campaign import PLAN_DIR, PLAN_FILE, build_plan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    run = PROJECT_ROOT / args.run_dir
    cfg = load_config(run / "config_snapshot.yaml")
    plan_path = run / PLAN_DIR / PLAN_FILE
    pre_anchored = plan_path.exists() and (run / PLAN_DIR / AUDIT_DIRNAME / RECEIPT_FILE).exists()
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else build_plan(cfg, run.name)
    status = json.loads((run / "status.json").read_text())
    started = {e for s in status.get("sessions", []) if isinstance(s, dict) for e in s.get("experiments_started", [])}
    failures = [json.loads(line) for line in (run / "failures.jsonl").read_text().splitlines() if line.strip()]
    failed_exps = {f"{f['task']['strategy']}_{f['task']['asset']}" for f in failures if "task" in f}
    interrupted_dirs = sorted(p.name for p in (run / "interrupted").iterdir()) if (run / "interrupted").exists() else []

    node = GanacheNode().start()
    try:
        client = AnchorClient(node.url)
        plan_block = None
        if pre_anchored:
            plan_block = json.loads((run / PLAN_DIR / AUDIT_DIRNAME / RECEIPT_FILE).read_text())["block_number"]
        rows = []
        for e in plan["experiments"]:
            name = e["experiment"]
            d = run / "experiments" / name
            receipt = d / AUDIT_DIRNAME / RECEIPT_FILE
            row = {"experiment": name, "planned": True,
                   "started": name in started or d.exists() or any(i.startswith(name) for i in interrupted_dirs),
                   "interrupted_attempts": [i for i in interrupted_dirs if i == name or i.startswith(name + "_")],
                   "failed_tasks_recorded": name in failed_exps,
                   "incomplete_marker": (d / "INCOMPLETE").exists()}
            row["completed"] = receipt.exists() and not row["incomplete_marker"]
            if receipt.exists():
                rc = json.loads(receipt.read_text())
                row["registered"] = client.is_anchored(bytes.fromhex(rc["experiment_id"][2:]))
                row["anchor_block"] = rc["block_number"]
                row["anchored_after_plan"] = None if plan_block is None else rc["block_number"] > plan_block
                rep = verify_experiment(d, client, write_report=False, onchain_proofs=False)
                row["verified"] = rep["verified"]
                stored = pd.read_parquet(d / "oos_metrics.parquet")[["method", "seed"]].drop_duplicates()
                have = {(m, int(s)) for m, s in stored.itertuples(index=False)}
                want = {(t["method"], int(t["seed"])) for t in e["tasks"]}
                row["missing_tasks"] = sorted(map(list, want - have))
                row["unexpected_tasks"] = sorted(map(list, have - want))
            else:
                row.update(registered=False, verified=False, missing_tasks=e["tasks"], unexpected_tasks=[])
            rows.append(row)
        actual = {p.name for p in (run / "experiments").iterdir()} if (run / "experiments").exists() else set()
        unexpected_exps = sorted(actual - {e["experiment"] for e in plan["experiments"]})
    finally:
        node.stop()

    summary = {
        "campaign": run.name,
        "plan_source": "anchored before execution" if pre_anchored else
                       "regenerated from config snapshot after execution (no pre-execution commitment)",
        "plan_anchor_block": plan_block,
        "planned": len(rows),
        "started": sum(r["started"] for r in rows),
        "completed": sum(r["completed"] for r in rows),
        "with_recorded_task_failures": sum(r["failed_tasks_recorded"] for r in rows),
        "with_interrupted_attempts": sum(bool(r["interrupted_attempts"]) for r in rows),
        "registered": sum(r["registered"] for r in rows),
        "verified": sum(r["verified"] for r in rows),
        "all_anchored_after_plan": (all(r.get("anchored_after_plan") for r in rows if r["completed"])
                                    if pre_anchored else None),
        "missing_tasks_total": sum(len(r["missing_tasks"]) for r in rows),
        "unexpected_tasks_total": sum(len(r["unexpected_tasks"]) for r in rows),
        "unexpected_experiments": unexpected_exps,
        "experiments": rows,
    }
    out = PROJECT_ROOT / "results" / "analysis" / run.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "reconciliation.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "experiments"}, indent=2))
    ok = summary["completed"] == summary["planned"] == summary["verified"] and not summary["missing_tasks_total"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
