
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from beyondalgo.audit.chain import AnchorClient, GanacheNode
from beyondalgo.audit.pipeline import AUDIT_DIRNAME, verify_experiment
from beyondalgo.config import PROJECT_ROOT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="results/runs/<campaign_id>")
    ap.add_argument("--out", default=None, help="write a summary JSON here")
    args = ap.parse_args()
    run_dir = (PROJECT_ROOT / args.run_dir).resolve()
    node = GanacheNode().start()
    try:
        client = AnchorClient(node.url)
        targets = sorted(p.parent.parent for p in run_dir.glob(f"**/{AUDIT_DIRNAME}/audit_manifest.json"))
        main_targets = [t for t in targets if "interrupted" not in t.relative_to(run_dir).parts]
        reports = [verify_experiment(t, client, write_report=False) for t in main_targets]
        interrupted = []
        for t in sorted(set(targets) - set(main_targets)):
            name = re.sub(r"_\d{8}T\d{6}Z$", "", t.name)
            orig = (run_dir / "experiments" / name).relative_to(PROJECT_ROOT).as_posix()
            r = verify_experiment(t, client, write_report=False, relocated_from=orig)
            r["location"] = t.relative_to(PROJECT_ROOT).as_posix()
            interrupted.append(r)
    finally:
        node.stop()
    summary = {
        "run_dir": str(run_dir.relative_to(PROJECT_ROOT).as_posix()),
        "contract": client.address,
        "n_anchored_units": len(reports),
        "n_verified": sum(r["verified"] for r in reports),
        "n_leaves": sum(r["leaf_count"] for r in reports),
        "onchain_inclusion_checks": sum(r["chain"].get("onchain_inclusion_checked", 0) for r in reports),
        "failures": [{"experiment": r["experiment_label"], "problems": r["problems"]} for r in reports if not r["verified"]],
        "interrupted_attempts": [{"location": r["location"], "label": r["experiment_label"], "verified": r["verified"],
                                  "problem_types": sorted({p["type"] for p in r["problems"]})} for r in interrupted],
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))
    return 0 if summary["n_verified"] == summary["n_anchored_units"] else 1


if __name__ == "__main__":
    sys.exit(main())
