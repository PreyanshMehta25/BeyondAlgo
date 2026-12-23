
from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from web3 import Web3

from beyondalgo.config import PROJECT_ROOT
from beyondalgo.logging_utils import get_logger, log_event

log = get_logger("chain")

CHAIN_DIR = PROJECT_ROOT / "blockchain"
ARTIFACT = CHAIN_DIR / "build" / "ExperimentAnchor.json"
LOCAL_CHAIN_ID = 1337
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _assert_local(url: str) -> None:
    host = urlparse(url).hostname
    if host not in _LOCAL_HOSTS:
        raise ValueError(f"refusing non-local RPC endpoint {url!r}; only a local development chain is allowed")


class GanacheNode:

    def __init__(self, port: int = 8545, db_path: Path | None = None) -> None:
        self.port = port
        self.url = f"http://127.0.0.1:{port}"
        self.db_path = db_path or (CHAIN_DIR / "chaindb")
        self.proc: subprocess.Popen | None = None

    def is_up(self) -> bool:
        try:
            return Web3(Web3.HTTPProvider(self.url, request_kwargs={"timeout": 2})).is_connected()
        except Exception:
            return False

    def start(self, timeout: float = 90.0, attach_existing: bool = True) -> "GanacheNode":
        if self.is_up():
            if not attach_existing:
                raise RuntimeError(f"port {self.port} is already serving a chain not started by this process")
            return self
        node = shutil.which("node")
        if node is None:
            raise RuntimeError("Node.js is required to run the local Ganache chain")
        if not (CHAIN_DIR / "node_modules" / "ganache").exists():
            raise RuntimeError("Ganache is not installed; run `npm ci` in blockchain/")
        self.db_path.mkdir(parents=True, exist_ok=True)
        args = [node, str(CHAIN_DIR / "chain.js"), str(self.port), str(self.db_path)]
        log_file = open(self.db_path.parent / f"ganache_{self.port}.log", "a")
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=log_file, stderr=subprocess.STDOUT,
                                     cwd=CHAIN_DIR)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Ganache exited with code {self.proc.returncode}")
            if self.is_up():
                log_event(log, "ganache started", url=self.url, db=str(self.db_path))
                return self
            time.sleep(0.5)
        self.stop()
        raise TimeoutError("Ganache did not start in time")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                log_event(log, "ganache did not exit gracefully; killing", port=self.port)
                self.proc.kill()
        self.proc = None


@dataclass
class AnchorRecord:
    merkle_root: str
    manifest_hash: str
    leaf_count: int
    timestamp: int
    block_number: int
    submitter: str


def load_artifact() -> dict:
    return json.loads(ARTIFACT.read_text())


class AnchorClient:

    def __init__(self, url: str = "http://127.0.0.1:8545", deployment_file: Path | None = None) -> None:
        _assert_local(url)
        self.w3 = Web3(Web3.HTTPProvider(url))
        if not self.w3.is_connected():
            raise ConnectionError(f"no local chain at {url}")
        chain_id = self.w3.eth.chain_id
        if chain_id != LOCAL_CHAIN_ID:
            raise ValueError(f"unexpected chain id {chain_id}; expected local chain {LOCAL_CHAIN_ID}")
        self.account = self.w3.eth.accounts[0]
        self.artifact = load_artifact()
        self.deployment_file = deployment_file or (CHAIN_DIR / "deployment.json")
        self.contract = self._attach_or_deploy()

    def _attach_or_deploy(self):
        abi = self.artifact["abi"]
        if self.deployment_file.exists():
            dep = json.loads(self.deployment_file.read_text())
            addr = Web3.to_checksum_address(dep["address"])
            if self._code_matches(addr):
                return self.w3.eth.contract(address=addr, abi=abi)
            log_event(log, "recorded deployment not found on chain; redeploying", address=addr)
        factory = self.w3.eth.contract(abi=abi, bytecode=self.artifact["bytecode"])
        tx = factory.constructor().transact({"from": self.account})
        rcpt = self.w3.eth.wait_for_transaction_receipt(tx)
        if rcpt.status != 1:
            raise RuntimeError("contract deployment failed")
        dep = {
            "address": rcpt.contractAddress, "tx_hash": rcpt.transactionHash.hex(),
            "block_number": rcpt.blockNumber, "chain_id": self.w3.eth.chain_id, "deployer": self.account,
            "compiler": self.artifact["compiler"], "source_sha256": self.artifact["sourceSha256"],
        }
        self.deployment_file.write_text(json.dumps(dep, indent=2))
        log_event(log, "contract deployed", **dep)
        return self.w3.eth.contract(address=rcpt.contractAddress, abi=abi)

    def _code_matches(self, addr: str) -> bool:
        code = bytes(self.w3.eth.get_code(addr))
        if not code:
            return False
        owner = self.w3.eth.contract(address=addr, abi=self.artifact["abi"]).functions.owner().call()
        owner_word = bytes(12) + bytes.fromhex(owner[2:])
        expected = bytes.fromhex(self.artifact["deployedBytecode"][2:])
        return code.replace(owner_word, bytes(32)) == expected

    @property
    def address(self) -> str:
        return self.contract.address

    def anchor(self, experiment_id: bytes, merkle_root: bytes, manifest_hash: bytes, leaf_count: int) -> dict:
        tx = self.contract.functions.anchor(experiment_id, merkle_root, manifest_hash, leaf_count).transact(
            {"from": self.account})
        rcpt = self.w3.eth.wait_for_transaction_receipt(tx)
        if rcpt.status != 1:
            raise RuntimeError("anchor transaction reverted")
        events = self.contract.events.ExperimentAnchored().process_receipt(rcpt)
        if len(events) != 1 or events[0]["args"]["merkleRoot"] != merkle_root:
            raise RuntimeError("anchor event missing or inconsistent")
        block = self.w3.eth.get_block(rcpt.blockNumber)
        return {
            "tx_hash": rcpt.transactionHash.hex(), "block_number": rcpt.blockNumber,
            "block_hash": rcpt.blockHash.hex(), "block_timestamp": block.timestamp,
            "gas_used": rcpt.gasUsed, "status": rcpt.status, "contract": self.address,
            "chain_id": self.w3.eth.chain_id, "from": rcpt["from"],
        }

    def is_anchored(self, experiment_id: bytes) -> bool:
        return bool(self.contract.functions.isAnchored(experiment_id).call())

    def get_anchor(self, experiment_id: bytes) -> AnchorRecord:
        a = self.contract.functions.getAnchor(experiment_id).call()
        return AnchorRecord("0x" + a[0].hex(), "0x" + a[1].hex(), a[2], a[3], a[4], a[5])

    def verify_inclusion(self, experiment_id: bytes, leaf: bytes, proof: list[bytes]) -> bool:
        return bool(self.contract.functions.verifyInclusion(experiment_id, leaf, proof).call())
