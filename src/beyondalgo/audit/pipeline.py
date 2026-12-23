
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from beyondalgo.audit.chain import AnchorClient
from beyondalgo.audit.merkle import MerkleTree, leaf_hash, verify_proof
from beyondalgo.config import PROJECT_ROOT
from beyondalgo.data.provenance import sha256_file

AUDIT_DIRNAME = "audit"
MANIFEST_FILE = "audit_manifest.json"
RECEIPT_FILE = "anchor_receipt.json"
REPORT_FILE = "verification_report.json"


def rel(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def experiment_id(label: str) -> bytes:
    return hashlib.sha256(label.encode("utf-8")).digest()


def canonical_json(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def collect_artifacts(exp_dir: Path, extra: list[Path] = ()) -> list[Path]:
    files = [p for p in exp_dir.rglob("*") if p.is_file() and AUDIT_DIRNAME not in p.relative_to(exp_dir).parts]
    files += [Path(p) for p in extra]
    uniq = sorted({rel(p): p for p in files}.items())
    return [p for _, p in uniq]


def build_manifest(label: str, artifacts: list[Path]) -> dict:
    entries = []
    for p in artifacts:
        digest = sha256_file(p)
        entries.append({"path": rel(p), "sha256": digest, "bytes": p.stat().st_size,
                        "leaf": leaf_hash(rel(p), digest).hex()})
    entries.sort(key=lambda e: e["path"])
    tree = MerkleTree.build([bytes.fromhex(e["leaf"]) for e in entries])
    return {
        "experiment_label": label,
        "experiment_id": "0x" + experiment_id(label).hex(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hash_algorithm": "SHA-256",
        "merkle_convention": "leaf=H(0x00||path||0x00||digest); node=H(0x01||min||max); odd node promoted",
        "leaf_count": len(entries),
        "merkle_root": "0x" + tree.root.hex(),
        "artifacts": entries,
    }


def manifest_hash(manifest: dict) -> bytes:
    return hashlib.sha256(canonical_json(manifest)).digest()


def audit_experiment(exp_dir: Path, label: str, client: AnchorClient, extra: list[Path] = ()) -> dict:
    audit_dir = exp_dir / AUDIT_DIRNAME
    audit_dir.mkdir(exist_ok=True)
    man = build_manifest(label, collect_artifacts(exp_dir, extra))
    (audit_dir / MANIFEST_FILE).write_text(json.dumps(man, indent=2))
    eid = experiment_id(label)
    receipt = client.anchor(eid, bytes.fromhex(man["merkle_root"][2:]), manifest_hash(man), man["leaf_count"])
    receipt["experiment_id"] = man["experiment_id"]
    receipt["merkle_root"] = man["merkle_root"]
    receipt["manifest_sha256"] = "0x" + manifest_hash(man).hex()
    (audit_dir / RECEIPT_FILE).write_text(json.dumps(receipt, indent=2))
    report = verify_experiment(exp_dir, client)
    if not report["verified"]:
        raise RuntimeError(f"post-anchor verification failed for {label}: {report['problems']}")
    return report


def verify_experiment(exp_dir: Path, client: AnchorClient | None, write_report: bool = True,
                      onchain_proofs: bool = True, relocated_from: str | None = None) -> dict:
    new_prefix = rel(exp_dir)

    def locate(path: str) -> Path:
        if relocated_from and (path == relocated_from or path.startswith(relocated_from + "/")):
            return PROJECT_ROOT / (new_prefix + path[len(relocated_from):])
        return PROJECT_ROOT / path

    def original(path: str) -> str:
        if relocated_from and path.startswith(new_prefix + "/"):
            return relocated_from + path[len(new_prefix):]
        return path

    audit_dir = exp_dir / AUDIT_DIRNAME
    man = json.loads((audit_dir / MANIFEST_FILE).read_text())
    problems: list[dict] = []
    leaves: list[bytes] = []
    for e in man["artifacts"]:
        p = locate(e["path"])
        if not p.exists():
            problems.append({"type": "missing", "path": e["path"]})
            leaves.append(bytes.fromhex(e["leaf"]))
            continue
        digest = sha256_file(p)
        if digest != e["sha256"]:
            problems.append({"type": "modified", "path": e["path"], "expected": e["sha256"], "actual": digest})
        leaves.append(leaf_hash(e["path"], digest))
    recorded = {e["path"] for e in man["artifacts"]}
    current = {original(rel(p)) for p in exp_dir.rglob("*")
               if p.is_file() and AUDIT_DIRNAME not in p.relative_to(exp_dir).parts}
    for extra in sorted(current - recorded):
        problems.append({"type": "unanchored", "path": extra})

    recomputed = MerkleTree.build(leaves)
    root_hex = "0x" + recomputed.root.hex()
    if root_hex != man["merkle_root"]:
        problems.append({"type": "root_mismatch_with_manifest", "manifest": man["merkle_root"], "recomputed": root_hex})

    stored_tree = MerkleTree.build([bytes.fromhex(e["leaf"]) for e in man["artifacts"]])
    proofs_ok = all(verify_proof(stored_tree.leaves[i], stored_tree.proof(i), stored_tree.root)
                    for i in range(len(stored_tree.leaves)))
    if not proofs_ok:
        problems.append({"type": "offchain_proof_failure"})

    chain: dict = {"checked": client is not None}
    if client is not None:
        eid = bytes.fromhex(man["experiment_id"][2:])
        if not client.is_anchored(eid):
            problems.append({"type": "not_anchored"})
        else:
            rec = client.get_anchor(eid)
            chain.update(rec.__dict__)
            chain["contract"] = client.address
            if rec.merkle_root != root_hex:
                problems.append({"type": "root_mismatch_with_chain", "chain": rec.merkle_root, "recomputed": root_hex})
            if rec.manifest_hash != "0x" + manifest_hash(man).hex():
                problems.append({"type": "manifest_hash_mismatch_with_chain"})
            if onchain_proofs:
                bad = [man["artifacts"][i]["path"] for i in range(len(leaves))
                       if not client.verify_inclusion(eid, leaves[i], recomputed.proof(i))]
                chain["onchain_inclusion_checked"] = len(leaves)
                chain["onchain_inclusion_failed"] = len(bad)
                if bad and not any(p["type"] in ("modified", "missing") for p in problems):
                    problems.append({"type": "onchain_inclusion_failure", "paths": bad})

    report = {
        "experiment_label": man["experiment_label"],
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "leaf_count": man["leaf_count"],
        "recomputed_root": root_hex,
        "manifest_root": man["merkle_root"],
        "chain": chain,
        "problems": problems,
        "verified": not problems,
    }
    if write_report:
        (audit_dir / REPORT_FILE).write_text(json.dumps(report, indent=2, default=str))
    return report
