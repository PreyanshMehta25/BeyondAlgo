from __future__ import annotations

import hashlib
import json
import shutil

import pytest
from web3.exceptions import ContractLogicError

from beyondalgo.audit.chain import AnchorClient, GanacheNode, _assert_local
from beyondalgo.audit.merkle import MerkleTree, leaf_hash, node_hash, verify_proof
from beyondalgo.audit.pipeline import (AUDIT_DIRNAME, MANIFEST_FILE, audit_experiment, build_manifest,
                                       collect_artifacts, experiment_id, verify_experiment)
from beyondalgo.config import PROJECT_ROOT


def _leaves(n):
    return [leaf_hash(f"f{i}.txt", hashlib.sha256(str(i).encode()).hexdigest()) for i in range(n)]


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 9, 16, 33])
def test_merkle_proofs_valid_for_every_leaf(n):
    t = MerkleTree.build(_leaves(n))
    for i in range(n):
        assert verify_proof(t.leaves[i], t.proof(i), t.root)


def test_merkle_detects_tampering_and_is_order_sensitive_only_through_paths():
    leaves = _leaves(6)
    t = MerkleTree.build(leaves)
    forged = leaf_hash("f2.txt", hashlib.sha256(b"evil").hexdigest())
    assert not verify_proof(forged, t.proof(2), t.root)
    assert MerkleTree.build(leaves[:5]).root != t.root
    assert MerkleTree.build(leaves + _leaves(7)[6:]).root != t.root
    assert leaf_hash("a", "00" * 32) != leaf_hash("b", "00" * 32)


def test_domain_separation():
    a, b = _leaves(2)
    assert node_hash(a, b) == node_hash(b, a)
    assert node_hash(a, b) != hashlib.sha256(b"\x00" + min(a, b) + max(a, b)).digest()
    with pytest.raises(ValueError):
        leaf_hash("x", "abcd")
    with pytest.raises(ValueError):
        MerkleTree.build([])


def test_known_vector():
    d = hashlib.sha256(b"hello").hexdigest()
    leaf = leaf_hash("a/b.txt", d)
    assert leaf == hashlib.sha256(b"\x00a/b.txt\x00" + bytes.fromhex(d)).digest()
    assert MerkleTree.build([leaf]).root == leaf


def test_refuses_remote_rpc():
    with pytest.raises(ValueError):
        _assert_local("https://mainnet.infura.io/v3/x")
    with pytest.raises(ValueError):
        _assert_local("http://10.0.0.5:8545")
    _assert_local("http://127.0.0.1:8545")




@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    db = tmp_path_factory.mktemp("chaindb")
    node = GanacheNode(port=8547, db_path=db).start(attach_existing=False)
    client = AnchorClient(node.url, deployment_file=db / "deployment.json")
    yield client
    node.stop()


@pytest.fixture
def exp_dir():
    d = PROJECT_ROOT / "results" / "_test_audit" / f"exp_{hashlib.sha256(str(id(object())).encode()).hexdigest()[:8]}"
    d.mkdir(parents=True)
    (d / "a.json").write_text(json.dumps({"x": 1}))
    (d / "b.csv").write_text("t,r\n0,0.1\n")
    (d / "sub").mkdir()
    (d / "sub" / "c.txt").write_text("trade log")
    yield d
    shutil.rmtree(d.parent, ignore_errors=True)


@pytest.mark.chain
def test_contract_anchor_and_read(chain):
    eid = experiment_id("unit/contract")
    root = hashlib.sha256(b"root").digest()
    mh = hashlib.sha256(b"manifest").digest()
    rcpt = chain.anchor(eid, root, mh, 3)
    assert rcpt["status"] == 1 and rcpt["chain_id"] == 1337
    rec = chain.get_anchor(eid)
    assert rec.merkle_root == "0x" + root.hex() and rec.leaf_count == 3 and rec.block_number == rcpt["block_number"]
    assert chain.is_anchored(eid)
    assert chain.contract.functions.experimentCount().call() >= 1


@pytest.mark.chain
def test_contract_rejects_invalid_operations(chain):
    eid = experiment_id("unit/reject")
    root = hashlib.sha256(b"r").digest()
    chain.anchor(eid, root, root, 1)
    with pytest.raises(ContractLogicError):
        chain.contract.functions.anchor(eid, root, root, 1).transact({"from": chain.account})
    with pytest.raises(ContractLogicError):
        chain.contract.functions.anchor(experiment_id("unit/zero"), b"\x00" * 32, root, 1).transact(
            {"from": chain.account})
    with pytest.raises(ContractLogicError):
        chain.contract.functions.anchor(experiment_id("unit/empty"), root, root, 0).transact({"from": chain.account})
    with pytest.raises(ContractLogicError):
        chain.contract.functions.anchor(experiment_id("unit/other"), root, root, 1).transact(
            {"from": chain.w3.eth.accounts[1]})
    with pytest.raises(ContractLogicError):
        chain.get_anchor(experiment_id("unit/never"))


@pytest.mark.chain
def test_solidity_and_python_merkle_agree(chain):
    leaves = _leaves(11)
    t = MerkleTree.build(leaves)
    eid = experiment_id("unit/parity")
    chain.anchor(eid, t.root, t.root, len(leaves))
    for i in range(len(leaves)):
        assert chain.verify_inclusion(eid, leaves[i], t.proof(i))
    assert not chain.verify_inclusion(eid, _leaves(12)[11], t.proof(0))


@pytest.mark.chain
def test_audit_pipeline_end_to_end_and_tamper_detection(chain, exp_dir):
    rep = audit_experiment(exp_dir, f"unit/{exp_dir.name}", chain)
    assert rep["verified"] and rep["chain"]["onchain_inclusion_failed"] == 0
    assert (exp_dir / AUDIT_DIRNAME / "anchor_receipt.json").exists()

    (exp_dir / "a.json").write_text(json.dumps({"x": 2}))
    (exp_dir / "sub" / "c.txt").unlink()
    (exp_dir / "new.txt").write_text("injected")
    rep = verify_experiment(exp_dir, chain)
    types = sorted(p["type"] for p in rep["problems"])
    assert not rep["verified"]
    assert "modified" in types and "missing" in types and "unanchored" in types
    assert "root_mismatch_with_chain" in types


@pytest.mark.chain
def test_manifest_tampering_detected_by_chain(chain, exp_dir):
    audit_experiment(exp_dir, f"unit/m_{exp_dir.name}", chain)
    mpath = exp_dir / AUDIT_DIRNAME / MANIFEST_FILE
    man = json.loads(mpath.read_text())
    (exp_dir / "b.csv").write_text("t,r\n0,9.9\n")
    forged = build_manifest(man["experiment_label"], collect_artifacts(exp_dir))
    forged["created_utc"] = man["created_utc"]
    mpath.write_text(json.dumps(forged))
    rep = verify_experiment(exp_dir, chain)
    types = {p["type"] for p in rep["problems"]}
    assert "root_mismatch_with_chain" in types and "manifest_hash_mismatch_with_chain" in types


@pytest.mark.chain
def test_chain_persists_across_restart(tmp_path):
    db = tmp_path / "db"
    node = GanacheNode(port=8548, db_path=db).start(attach_existing=False)
    c1 = AnchorClient(node.url, deployment_file=db / "dep.json")
    eid = experiment_id("unit/persist")
    root = hashlib.sha256(b"p").digest()
    c1.anchor(eid, root, root, 1)
    node.stop()
    node = GanacheNode(port=8548, db_path=db).start(attach_existing=False)
    try:
        c2 = AnchorClient(node.url, deployment_file=db / "dep.json")
        assert c2.address == c1.address
        assert c2.get_anchor(eid).merkle_root == "0x" + root.hex()
    finally:
        node.stop()
