
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from beyondalgo.audit.merkle import MerkleTree, leaf_hash
from beyondalgo.config import PROJECT_ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    run = PROJECT_ROOT / args.run_dir
    per_strategy: dict[str, int] = defaultdict(int)
    per_exp_counts = Counter()
    paths, digests = [], []
    roots_ok = 0
    units = sorted(run.glob("experiments/*/audit/audit_manifest.json"))
    for p in units:
        m = json.loads(p.read_text())
        s = p.parent.parent.name.split("_")[0]
        per_strategy[s] += m["leaf_count"]
        per_exp_counts[m["leaf_count"]] += 1
        paths += [a["path"] for a in m["artifacts"]]
        digests += [a["sha256"] for a in m["artifacts"]]
        tree = MerkleTree.build([leaf_hash(a["path"], a["sha256"]) for a in m["artifacts"]])
        roots_ok += ("0x" + tree.root.hex()) == m["merkle_root"] and len(m["artifacts"]) == m["leaf_count"]
    extra_units = {}
    for name in ("campaign_audit", "campaign_plan"):
        f = run / name / "audit" / "audit_manifest.json"
        if f.exists():
            m = json.loads(f.read_text())
            extra_units[name] = m
            paths += [a["path"] for a in m["artifacts"]]
            digests += [a["sha256"] for a in m["artifacts"]]
            tree = MerkleTree.build([leaf_hash(a["path"], a["sha256"]) for a in m["artifacts"]])
            roots_ok += ("0x" + tree.root.hex()) == m["merkle_root"]
    exp_leaves = sum(per_strategy.values())
    shared = [p for p, c in Counter(paths).items() if c > 1]
    res = {
        "campaign": run.name,
        "experiment_units": len(units),
        "leaves_per_experiment": dict(per_exp_counts),
        "leaves_by_strategy": dict(per_strategy),
        "experiment_leaves": exp_leaves,
        "campaign_root_leaves": extra_units.get("campaign_audit", {}).get("leaf_count", 0),
        "plan_leaves": extra_units.get("campaign_plan", {}).get("leaf_count", 0),
        "total_committed_leaves": len(paths),
        "unique_paths": len(set(paths)),
        "unique_file_digests": len(set(digests)),
        "paths_committed_more_than_once": len(shared),
        "examples_of_shared_paths": sorted(shared)[:6],
        "roots_recomputed_ok": roots_ok,
        "roots_total": len(units) + len(extra_units),
    }
    out = PROJECT_ROOT / "results" / "analysis" / run.name / "artifact_count_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
