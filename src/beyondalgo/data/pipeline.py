
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from beyondalgo.config import PROJECT_ROOT, DataConfig
from beyondalgo.data.loader import find_raw_file, load_raw_csv
from beyondalgo.data.provenance import sha256_file, sha256_frame
from beyondalgo.data.resample import resample_ohlcv
from beyondalgo.data.validation import validate_and_clean
from beyondalgo.logging_utils import get_logger, log_event

log = get_logger("data")
MANIFEST_NAME = "data_manifest.json"


def _processed_dir(cfg: DataConfig) -> Path:
    return PROJECT_ROOT / cfg.processed_dir


def prepare_asset(cfg: DataConfig, asset: str) -> dict:
    info = find_raw_file(PROJECT_ROOT / cfg.raw_dir, asset, cfg.quote, cfg.exchange)
    if info.start > cfg.start_ts or info.end < cfg.end_ts - pd.Timedelta(minutes=1):
        raise ValueError(f"{asset}: raw file [{info.start}, {info.end}] does not cover [{cfg.start}, {cfg.end})")
    raw_hash = sha256_file(info.path)
    raw = load_raw_csv(info.path)
    clean, report = validate_and_clean(raw, cfg.start_ts, cfg.end_ts)
    bars = resample_ohlcv(clean, cfg.bar, cfg.start_ts, cfg.end_ts)
    out = _processed_dir(cfg) / f"{asset}_{cfg.quote}_{cfg.bar}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(out, compression="zstd")
    entry = {
        "asset": asset,
        "raw_file": info.path.name,
        "raw_sha256": raw_hash,
        "raw_rows_total": int(len(raw)),
        "processed_file": out.name,
        "processed_sha256": sha256_frame(bars),
        "processed_file_sha256": sha256_file(out),
        "n_bars": int(len(bars)),
        "n_filled_bars": int(bars["filled"].sum()),
        "n_partial_bars": int(((bars["n_minutes"] > 0) & (bars["n_minutes"] < 60)).sum()),
        "validation": report.to_dict(),
    }
    log_event(log, "prepared asset", asset=asset, n_bars=entry["n_bars"], filled=entry["n_filled_bars"],
              missing_minutes=report.missing_minutes)
    return entry


def prepare_all(cfg: DataConfig) -> dict:
    entries = {a: prepare_asset(cfg, a) for a in cfg.assets}
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "exchange": cfg.exchange,
        "quote": cfg.quote,
        "bar": cfg.bar,
        "start": cfg.start,
        "end": cfg.end,
        "assets": entries,
    }
    path = _processed_dir(cfg) / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_manifest(cfg: DataConfig) -> dict:
    return json.loads((_processed_dir(cfg) / MANIFEST_NAME).read_text())


def load_bars(cfg: DataConfig, asset: str, verify: bool = True) -> pd.DataFrame:
    manifest = load_manifest(cfg)
    entry = manifest["assets"][asset]
    if manifest["start"] != cfg.start or manifest["end"] != cfg.end or manifest["bar"] != cfg.bar:
        raise ValueError("processed data were built for a different window or bar size; re-run prepare_data")
    bars = pd.read_parquet(_processed_dir(cfg) / entry["processed_file"])
    if verify and sha256_frame(bars) != entry["processed_sha256"]:
        raise ValueError(f"{asset}: processed data hash mismatch (file modified?)")
    return bars
