
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DataConfig:
    raw_dir: str
    processed_dir: str
    exchange: str
    quote: str
    assets: tuple[str, ...]
    bar: str
    start: str
    end: str

    @property
    def start_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.start)

    @property
    def end_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.end)


@dataclass(frozen=True)
class WalkForwardConfig:
    scheme: str
    first_train_start: str
    train_months: int
    test_months: int
    step_months: int
    last_test_end: str


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float
    commission_per_side: float
    slippage_per_side: float
    execution: str
    periods_per_year: int
    flat_at_window_start: bool
    close_at_window_end: bool

    @property
    def cost_per_side(self) -> float:
        return self.commission_per_side + self.slippage_per_side


@dataclass(frozen=True)
class OptimizationConfig:
    objective: str
    n_trials: int
    budget_checkpoints: tuple[int, ...]
    n_seeds: int
    seed_offset: int
    methods: tuple[str, ...]
    tpe_n_startup_trials: int
    benchmarks: tuple[str, ...] = ("baseline",)


@dataclass(frozen=True)
class StatisticsConfig:
    bootstrap_resamples: int
    block_bootstrap_mean_block_days: int
    alpha: float
    pbo_partitions: int


@dataclass(frozen=True)
class RuntimeConfig:
    n_workers: int
    results_dir: str


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str
    data: DataConfig
    walk_forward: WalkForwardConfig
    backtest: BacktestConfig
    optimization: OptimizationConfig
    strategies: tuple[str, ...]
    statistics: StatisticsConfig
    runtime: RuntimeConfig
    source_path: str = field(default="", compare=False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("source_path", None)
        if tuple(d["optimization"].get("benchmarks", ())) == ("baseline",):
            d["optimization"].pop("benchmarks")
        return d

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


def _tuplify(d: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    out = dict(d)
    for k in keys:
        if k in out:
            out[k] = tuple(out[k])
    return out


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    cfg = ExperimentConfig(
        experiment_name=raw["experiment_name"],
        data=DataConfig(**_tuplify(raw["data"], ["assets"])),
        walk_forward=WalkForwardConfig(**raw["walk_forward"]),
        backtest=BacktestConfig(**raw["backtest"]),
        optimization=OptimizationConfig(**_tuplify(raw["optimization"], ["budget_checkpoints", "methods", "benchmarks"])),
        strategies=tuple(raw["strategies"]),
        statistics=StatisticsConfig(**raw["statistics"]),
        runtime=RuntimeConfig(**raw["runtime"]),
        source_path=str(path),
    )
    validate_config(cfg)
    return cfg


def validate_config(cfg: ExperimentConfig) -> None:
    o = cfg.optimization
    if o.n_trials <= 0 or o.n_seeds <= 0:
        raise ValueError("n_trials and n_seeds must be positive")
    if max(o.budget_checkpoints) != o.n_trials:
        raise ValueError("the largest budget checkpoint must equal n_trials")
    if any(b <= 0 or b > o.n_trials for b in o.budget_checkpoints):
        raise ValueError("budget checkpoints must lie in (0, n_trials]")
    if set(o.methods) - {"random", "bayes", "cmaes"}:
        raise ValueError(f"unknown optimization method in {o.methods}")
    if set(o.benchmarks) - {"baseline", "adjusted", "center", "grid"}:
        raise ValueError(f"unknown benchmark in {o.benchmarks}")
    if not o.methods and not o.benchmarks:
        raise ValueError("a campaign needs at least one method or benchmark")
    if cfg.backtest.execution != "next_open":
        raise ValueError("only next_open execution is supported")
    if cfg.data.start_ts >= pd.Timestamp(cfg.walk_forward.first_train_start):
        raise ValueError("warm-up start must precede the first training window")
