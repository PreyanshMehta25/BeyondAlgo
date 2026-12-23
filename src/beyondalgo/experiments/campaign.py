
from __future__ import annotations

import json
import multiprocessing as mp
import shutil
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from beyondalgo.audit.chain import AnchorClient, GanacheNode
from beyondalgo.audit.pipeline import AUDIT_DIRNAME, RECEIPT_FILE, audit_experiment, experiment_id, verify_experiment
from beyondalgo.config import PROJECT_ROOT, ExperimentConfig, load_config
from beyondalgo.data.loader import find_raw_file
from beyondalgo.experiments.manifest import build_campaign_manifest, git_state
from beyondalgo.experiments.tasks import Task, run_task
from beyondalgo.logging_utils import get_logger, log_event

log = get_logger("campaign")
RESULT_TABLES = ("trials", "selections", "oos_metrics", "oos_daily", "trades", "positions")

_WORKER_CFG: ExperimentConfig | None = None


def _init_worker(config_path: str) -> None:
    global _WORKER_CFG
    _WORKER_CFG = load_config(config_path)


def _run(task: Task) -> tuple[Task, dict | None, str | None]:
    try:
        return task, run_task(_WORKER_CFG, task), None
    except Exception:
        return task, None, traceback.format_exc()


def make_tasks(cfg: ExperimentConfig, experiments: list[tuple[str, str]]) -> list[Task]:
    tasks = []
    for strat, asset in experiments:
        for bench in cfg.optimization.benchmarks:
            tasks.append(Task(strat, asset, bench, -1))
        for method in cfg.optimization.methods:
            for k in range(cfg.optimization.n_seeds):
                tasks.append(Task(strat, asset, method, k))
    return tasks


def new_campaign_id(cfg: ExperimentConfig) -> str:
    return f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{cfg.fingerprint()[:8]}"


def write_experiment(exp_dir: Path, parts: list[dict]) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    for name in RESULT_TABLES:
        frames = [p[name] for p in parts if len(p[name])]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        df.to_parquet(exp_dir / f"{name}.parquet", compression="zstd", index=False)


def shared_inputs(cfg: ExperimentConfig, run_dir: Path, asset: str) -> list[Path]:
    proc = PROJECT_ROOT / cfg.data.processed_dir
    return [
        run_dir / "manifest.json",
        run_dir / "config_snapshot.yaml",
        proc / "data_manifest.json",
        proc / f"{asset}_{cfg.data.quote}_{cfg.data.bar}.parquet",
        find_raw_file(PROJECT_ROOT / cfg.data.raw_dir, asset, cfg.data.quote, cfg.data.exchange).path,
    ]


PLAN_DIR = "campaign_plan"
PLAN_FILE = "planned_manifest.json"


def build_plan(cfg: ExperimentConfig, campaign_id: str) -> dict:
    from beyondalgo.data.pipeline import load_bars
    from beyondalgo.validation.walkforward import make_folds

    idx = load_bars(cfg.data, cfg.data.assets[0]).index
    n_folds = len(make_folds(cfg.walk_forward, idx))
    experiments = []
    for s in cfg.strategies:
        for a in cfg.data.assets:
            tasks = make_tasks(cfg, [(s, a)])
            experiments.append({
                "experiment": f"{s}_{a}", "label": f"{campaign_id}/{s}_{a}",
                "tasks": [{"method": t.method, "seed": t.seed} for t in tasks],
            })
    n_opt_tasks = sum(1 for e in experiments for t in e["tasks"] if t["method"] in cfg.optimization.methods)
    return {
        "campaign_id": campaign_id,
        "config_fingerprint": cfg.fingerprint(),
        "config": cfg.to_dict(),
        "git": git_state(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_experiments": len(experiments),
        "n_tasks": sum(len(e["tasks"]) for e in experiments),
        "n_folds": n_folds,
        "n_trials_per_optimizer_fold": cfg.optimization.n_trials,
        "expected_optimizer_runs": n_opt_tasks * n_folds,
        "expected_training_backtests_by_optimizers": n_opt_tasks * n_folds * cfg.optimization.n_trials,
        "experiments": experiments,
    }


def run_campaign(config_path: str, campaign_id: str | None = None, allow_dirty: bool = False,
                 only: list[tuple[str, str]] | None = None, audit: bool = True, plan_only: bool = False) -> Path:
    cfg = load_config(config_path)
    resume = campaign_id is not None
    campaign_id = campaign_id or new_campaign_id(cfg)
    run_dir = PROJECT_ROOT / cfg.runtime.results_dir / "runs" / campaign_id
    if not resume:
        if run_dir.exists():
            raise FileExistsError(f"{run_dir} exists; campaigns are never overwritten")
        run_dir.mkdir(parents=True)
        man = build_campaign_manifest(cfg, campaign_id)
        if man["git"]["dirty"] and not allow_dirty:
            shutil.rmtree(run_dir)
            raise RuntimeError("working tree has uncommitted changes; commit first (or pass allow_dirty)")
        (run_dir / "manifest.json").write_text(json.dumps(man, indent=2))
        shutil.copyfile(config_path, run_dir / "config_snapshot.yaml")
        (run_dir / "failures.jsonl").touch()
        if plan_only:
            plan_dir = run_dir / PLAN_DIR
            plan_dir.mkdir()
            (plan_dir / PLAN_FILE).write_text(json.dumps(build_plan(cfg, campaign_id), indent=2))
            node = GanacheNode().start()
            try:
                rep = audit_experiment(plan_dir, f"{campaign_id}/plan", AnchorClient(node.url),
                                       [run_dir / "manifest.json", run_dir / "config_snapshot.yaml"])
            finally:
                node.stop()
            log_event(log, "campaign plan anchored before execution", campaign=campaign_id,
                      root=rep["recomputed_root"])
            return run_dir

    plan_dir = run_dir / PLAN_DIR
    if plan_dir.exists():
        if not (plan_dir / AUDIT_DIRNAME / RECEIPT_FILE).exists():
            raise RuntimeError("campaign plan exists but was never anchored")
        node = GanacheNode().start()
        try:
            rep = verify_experiment(plan_dir, AnchorClient(node.url), write_report=False)
        finally:
            node.stop()
        if not rep["verified"]:
            raise RuntimeError(f"campaign plan failed verification: {rep['problems']}")

    all_experiments = [(s, a) for s in cfg.strategies for a in cfg.data.assets]
    experiments = only or all_experiments
    exp_dir = run_dir / "experiments"

    def anchored(e: tuple[str, str]) -> bool:
        return (exp_dir / f"{e[0]}_{e[1]}" / AUDIT_DIRNAME / RECEIPT_FILE).exists()

    def finished(e: tuple[str, str]) -> bool:
        return anchored(e) and not (exp_dir / f"{e[0]}_{e[1]}" / "INCOMPLETE").exists()

    done = {e for e in experiments if finished(e)}
    todo = [e for e in experiments if e not in done]
    for s, a in todo:
        partial = exp_dir / f"{s}_{a}"
        if partial.exists():
            dest = run_dir / "interrupted" / f"{s}_{a}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
            dest.parent.mkdir(exist_ok=True)
            shutil.move(str(partial), str(dest))
            with open(run_dir / "failures.jsonl", "a") as fh:
                fh.write(json.dumps({"event": "partial_experiment_preserved", "experiment": f"{s}_{a}",
                                     "moved_to": dest.relative_to(run_dir).as_posix(),
                                     "utc": datetime.now(timezone.utc).isoformat()}) + "\n")
    tasks = make_tasks(cfg, todo)
    expected = defaultdict(int)
    for t in tasks:
        expected[(t.strategy, t.asset)] += 1
    log_event(log, "campaign start", campaign=campaign_id, experiments=len(todo), skipped=len(done), tasks=len(tasks))

    node = client = None
    if audit:
        node = GanacheNode().start()
        client = AnchorClient(node.url)

    collected: dict[tuple[str, str], list[dict]] = defaultdict(list)
    failed: set[tuple[str, str]] = set()
    status_path = run_dir / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {"campaign_id": campaign_id}
    status.setdefault("sessions", []).append({"utc": datetime.now(timezone.utc).isoformat(), "git": git_state(),
                                              "experiments_requested": len(experiments),
                                              "experiments_started": [f"{s}_{a}" for s, a in todo]})
    status.update(experiments_total=len(all_experiments),
                  experiments_completed=sum(finished(e) for e in all_experiments))
    status.setdefault("failed_tasks", 0)
    status.pop("complete", None)
    ctx = mp.get_context("spawn")
    try:
        with ctx.Pool(cfg.runtime.n_workers, initializer=_init_worker, initargs=(str(config_path),)) as pool:
            for task, out, err in pool.imap_unordered(_run, tasks, chunksize=1):
                key = (task.strategy, task.asset)
                if err is not None:
                    failed.add(key)
                    status["failed_tasks"] += 1
                    with open(run_dir / "failures.jsonl", "a") as fh:
                        fh.write(json.dumps({"task": task.__dict__, "utc": datetime.now(timezone.utc).isoformat(),
                                             "traceback": err}) + "\n")
                    log_event(log, "task failed", **task.__dict__)
                    collected[key].append(None)
                else:
                    collected[key].append(out)
                if len(collected[key]) == expected[key]:
                    parts = [p for p in collected.pop(key) if p is not None]
                    d = exp_dir / f"{key[0]}_{key[1]}"
                    write_experiment(d, parts)
                    if key in failed:
                        (d / "INCOMPLETE").write_text("one or more tasks failed; see failures.jsonl\n")
                    if audit:
                        label = f"{campaign_id}/{key[0]}_{key[1]}"
                        if client.is_anchored(experiment_id(label)):
                            label = f"{label}/attempt-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
                        rep = audit_experiment(d, label, client, shared_inputs(cfg, run_dir, key[1]))
                        log_event(log, "experiment anchored", experiment=d.name, root=rep["recomputed_root"])
                    status["experiments_completed"] += 1
                    (run_dir / "status.json").write_text(json.dumps(status, indent=2))
                    log_event(log, "experiment complete", experiment=d.name,
                              progress=f"{status['experiments_completed']}/{len(all_experiments)}")
        status["finished_utc"] = datetime.now(timezone.utc).isoformat()
        incomplete = [e for e in all_experiments if (exp_dir / f"{e[0]}_{e[1]}" / "INCOMPLETE").exists()]
        status["incomplete_experiments"] = [f"{s}_{a}" for s, a in incomplete]
        status["complete"] = all(finished(e) for e in all_experiments)
        (run_dir / "status.json").write_text(json.dumps(status, indent=2))
        if audit and status["complete"] and not (run_dir / "campaign_audit" / AUDIT_DIRNAME / RECEIPT_FILE).exists():
            anchor_campaign(run_dir, campaign_id, client)
    finally:
        if node is not None:
            node.stop()
    return run_dir


def anchor_campaign(run_dir: Path, campaign_id: str, client: AnchorClient) -> dict:
    target = run_dir / "campaign_audit"
    target.mkdir(exist_ok=True)
    extra = sorted((run_dir / "experiments").glob(f"*/{AUDIT_DIRNAME}/audit_manifest.json"))
    extra += [run_dir / "manifest.json", run_dir / "status.json", run_dir / "failures.jsonl"]
    if (run_dir / PLAN_DIR / PLAN_FILE).exists():
        extra.append(run_dir / PLAN_DIR / PLAN_FILE)
    return audit_experiment(target, f"{campaign_id}/campaign", client, extra)
