
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from beyondalgo.config import PROJECT_ROOT


def main() -> None:
    out_dir = PROJECT_ROOT / "commitments"
    out_dir.mkdir(exist_ok=True)
    campaigns = []
    for run in sorted((PROJECT_ROOT / "results" / "runs").iterdir()):
        man = json.loads((run / "manifest.json").read_text())
        units = []
        for rc in sorted(run.glob("**/audit/anchor_receipt.json")):
            r = json.loads(rc.read_text())
            m = json.loads((rc.parent / "audit_manifest.json").read_text())
            units.append({"unit": rc.parent.parent.relative_to(run).as_posix(), "label": m["experiment_label"],
                          "experiment_id": r["experiment_id"], "merkle_root": r["merkle_root"],
                          "manifest_sha256": r["manifest_sha256"], "leaf_count": m["leaf_count"],
                          "block_number": r["block_number"], "tx_hash": r["tx_hash"]})
        campaigns.append({"campaign_id": run.name, "experiment_name": man["config"]["experiment_name"],
                          "config_fingerprint": man["config_fingerprint"], "git_commit": man["git"]["commit"],
                          "anchored_units": units})
    doc = {"created_utc": datetime.now(timezone.utc).isoformat(),
           "note": "Hash-only commitment to all BeyondAlgo campaign artifacts (Merkle roots anchored on a "
                   "local development chain). Recompute with scripts/verify_audit.py.",
           "chain": {"type": "local Ganache development chain", "chain_id": 1337},
           "campaigns": campaigns}
    payload = json.dumps(doc, indent=2, sort_keys=True).encode()
    (out_dir / "commitments.json").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    (out_dir / "commitments.sha256").write_text(f"{digest}  commitments.json\n")
    print(f"{len(campaigns)} campaigns, {sum(len(c['anchored_units']) for c in campaigns)} roots; sha256 {digest}")


if __name__ == "__main__":
    main()
