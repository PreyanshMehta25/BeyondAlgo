
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata

from beyondalgo.config import PROJECT_ROOT, ExperimentConfig
from beyondalgo.data.pipeline import load_manifest
from beyondalgo.data.provenance import sha256_file

PACKAGES = ["numpy", "pandas", "pyarrow", "numba", "scipy", "optuna", "matplotlib", "web3", "PyYAML"]


def git_state() -> dict:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": None}


def environment() -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    node = None
    try:
        node = subprocess.run(["node", "--version"], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        pass
    lock = PROJECT_ROOT / "blockchain" / "package-lock.json"
    chain_pkgs = {}
    if lock.exists():
        pk = json.loads(lock.read_text()).get("packages", {})
        for name in ("ganache", "solc"):
            chain_pkgs[name] = pk.get(f"node_modules/{name}", {}).get("version")
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": versions,
        "node": node,
        "chain_toolchain": chain_pkgs,
    }


def build_campaign_manifest(cfg: ExperimentConfig, campaign_id: str) -> dict:
    data_manifest = load_manifest(cfg.data)
    return {
        "campaign_id": campaign_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg.to_dict(),
        "config_fingerprint": cfg.fingerprint(),
        "config_file": cfg.source_path,
        "git": git_state(),
        "environment": environment(),
        "data": {
            "manifest_file_sha256": sha256_file(PROJECT_ROOT / cfg.data.processed_dir / "data_manifest.json"),
            "assets": {a: {k: e[k] for k in ("raw_file", "raw_sha256", "processed_sha256", "n_bars", "n_filled_bars")}
                       for a, e in data_manifest["assets"].items()},
        },
    }
