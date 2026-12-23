from __future__ import annotations

import argparse
import json
import sys

from beyondalgo.audit.pipeline import AUDIT_DIRNAME, MANIFEST_FILE, manifest_hash, verify_experiment
from beyondalgo.config import PROJECT_ROOT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("campaigns", nargs="*", help="campaign ids (default: all in commitments.json)")
    ap.add_argument("--out", default=None, help="write a summary JSON here")
    args = ap.parse_args()

    commitments = json.loads((PROJECT_ROOT / "commitments" / "commitments.json").read_text())
    campaigns = [c for c in commitments["campaigns"] if not args.campaigns or c["campaign_id"] in args.campaigns]
    if not campaigns:
        print("no matching campaign in commitments/commitments.json", file=sys.stderr)
        return 2

    summary, n_fail = [], 0
    for camp in campaigns:
        run_dir = PROJECT_ROOT / "results" / "runs" / camp["campaign_id"]
        units = {"verified": 0, "failed": 0, "files_checked": 0, "files_not_available": 0, "failures": []}
        for unit in camp["anchored_units"]:
            exp_dir = run_dir / unit["unit"]
            man_path = exp_dir / AUDIT_DIRNAME / MANIFEST_FILE
            if not man_path.exists():
                units["failed"] += 1
                units["failures"].append({"unit": unit["unit"], "problem": "audit manifest missing"})
                continue
            man = json.loads(man_path.read_text())
            rep = verify_experiment(exp_dir, client=None, write_report=False)
            missing = [p for p in rep["problems"] if p["type"] == "missing"]
            problems = [p for p in rep["problems"] if p["type"] != "missing"]
            if rep["recomputed_root"] != unit["merkle_root"]:
                problems.append({"type": "root_differs_from_commitment",
                                 "commitment": unit["merkle_root"], "recomputed": rep["recomputed_root"]})
            if "0x" + manifest_hash(man).hex() != unit["manifest_sha256"]:
                problems.append({"type": "manifest_hash_differs_from_commitment"})
            if man["leaf_count"] != unit["leaf_count"]:
                problems.append({"type": "leaf_count_differs_from_commitment"})
            units["files_checked"] += man["leaf_count"] - len(missing)
            units["files_not_available"] += len(missing)
            if problems:
                units["failed"] += 1
                units["failures"].append({"unit": unit["unit"], "problems": problems})
            else:
                units["verified"] += 1
        n_fail += units["failed"]
        print(f"{camp['campaign_id']}: {units['verified']}/{len(camp['anchored_units'])} units match the "
              f"commitments; {units['files_checked']} leaves re-hashed, "
              f"{units['files_not_available']} not available locally (checked via manifest leaf only)")
        for f in units["failures"]:
            print(f"  FAIL {f}")
        summary.append({"campaign_id": camp["campaign_id"], **units})

    if args.out:
        (PROJECT_ROOT / args.out).write_text(json.dumps(summary, indent=2))
    print("OK" if n_fail == 0 else f"{n_fail} unit(s) failed")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
