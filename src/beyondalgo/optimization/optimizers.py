
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

import numpy as np
import optuna

from beyondalgo.strategies.base import ParamSpec, Strategy

optuna.logging.set_verbosity(optuna.logging.WARNING)

Objective = Callable[[dict[str, float]], float]


def derive_seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "little")


def make_sampler(method: str, seed: int, n_startup_trials: int) -> optuna.samplers.BaseSampler:
    if method == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if method == "bayes":
        return optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup_trials)
    if method == "cmaes":
        return optuna.samplers.CmaEsSampler(seed=seed, n_startup_trials=n_startup_trials,
                                            warn_independent_sampling=False)
    raise ValueError(f"unknown method {method!r}")


def suggest(trial: optuna.Trial, spec: ParamSpec) -> float:
    if spec.kind == "int":
        return trial.suggest_int(spec.name, int(spec.low), int(spec.high), log=spec.log)
    return trial.suggest_float(spec.name, spec.low, spec.high, log=spec.log)


@dataclass
class OptimizationTrace:

    params: list[dict[str, float]]
    values: np.ndarray

    def best_index(self, budget: int) -> int:
        if not 0 < budget <= len(self.values):
            raise ValueError("budget out of range")
        return int(np.argmax(self.values[:budget]))


def optimize(strategy: Strategy, objective: Objective, method: str, n_trials: int, seed: int,
             n_startup_trials: int = 10) -> OptimizationTrace:
    sampler = make_sampler(method, seed, n_startup_trials)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    params: list[dict[str, float]] = []
    values: list[float] = []

    def _obj(trial: optuna.Trial) -> float:
        p = {spec.name: suggest(trial, spec) for spec in strategy.space}
        v = float(objective(p))
        if not np.isfinite(v):
            raise ValueError(f"objective returned non-finite value {v} for {p}")
        params.append(p)
        values.append(v)
        return v

    study.optimize(_obj, n_trials=n_trials, catch=())
    if len(values) != n_trials:
        raise RuntimeError(f"expected {n_trials} completed trials, got {len(values)}")
    return OptimizationTrace(params, np.asarray(values))
