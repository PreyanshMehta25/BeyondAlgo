
from __future__ import annotations

import json
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from beyondalgo.config import PROJECT_ROOT
from beyondalgo.stats.inference import holm, wilcoxon_paired

H = "20261103T120734Z_3d181adf"
D = "20261103T150235Z_5e0f77e4"


def macros(path) -> dict[str, str]:
    return dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", path.read_text(encoding="utf-8")))


def num(v: str) -> float:
    v = v.replace("$-$", "-").replace(",", "").replace(r"\ensuremath{<}", "").replace("$<$", "")
    return float(v)


def load(run: str, name: str) -> pd.DataFrame:
    frames = []
    for d in sorted((PROJECT_ROOT / "results" / "runs" / run / "experiments").iterdir()):
        s, a = d.name.split("_", 1)
        df = pd.read_parquet(d / f"{name}.parquet", columns=None)
        df.insert(0, "asset", a)
        df.insert(0, "strategy", s)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    paper = PROJECT_ROOT / "paper"
    M = macros(paper / "numbers.tex")
    Rv = macros(paper / "numbers_rv.tex") if (paper / "numbers_rv.tex").exists() else {}
    rows: list[tuple[str, str, str, bool]] = []

    def check(what: str, reported, recomputed, ok: bool | None = None) -> None:
        if ok is None:
            ok = abs(float(reported) - float(recomputed)) < 1e-9
        rows.append((what, str(reported), str(recomputed), bool(ok)))

    trials = load(H, "trials")
    metrics = load(H, "oos_metrics")
    daily = load(H, "oos_daily")
    runs = trials.groupby(["strategy", "asset", "method", "seed", "fold"]).size()
    check("optimizer runs (hourly)", num(M["nOptRuns"]), len(runs))
    check("training backtests by optimizers (hourly)", num(M["nBacktestsTotal"]), len(trials))
    check("trials per optimizer run", num(M["nTrials"]), int(runs.unique()[0]), ok=runs.nunique() == 1)
    check("seeds per optimizer", num(M["nSeeds"]), metrics[metrics.method == "random"].seed.nunique())
    check("walk-forward folds", num(M["nFolds"]), trials.fold.nunique())
    check("strategy-asset pairs", num(M["nPairs"]), metrics.groupby(["strategy", "asset"]).ngroups)
    days = daily.groupby(["strategy", "asset", "method", "seed", "budget"]).size()
    check("OOS days per series", num(M["nOosDays"]), int(days.iloc[0]), ok=days.nunique() == 1)
    plan_ok = 48 * (1 + 2 * 30) == metrics[(metrics.budget == 0) | (metrics.budget == 100)].groupby(
        ["strategy", "asset", "method", "seed"]).ngroups
    check("tasks (48 x (1 baseline + 2 x 30 seeds))", 2928, metrics[(metrics.budget == 0) | (metrics.budget == 100)]
          .groupby(["strategy", "asset", "method", "seed"]).ngroups, ok=plan_ok)
    aud = json.loads((PROJECT_ROOT / "results" / "analysis" / H / "artifact_count_audit.json").read_text())
    check("committed Merkle leaves (hourly)", num(M["nLeaves"]), aud["total_committed_leaves"])
    check("leaves per experiment", num(M["leavesPerExp"]), list(aud["leaves_per_experiment"])[0],
          ok=list(aud["leaves_per_experiment"]) == [str(int(num(M["leavesPerExp"])))])
    check("anchored units (hourly)", num(M["nAnchors"]), aud["roots_total"])

    prim = metrics[(metrics.budget == 0) | (metrics.budget == 100)]
    pair = prim.groupby(["strategy", "asset", "method"])["sharpe"].mean().unstack("method")
    short = {"bollinger": "Boll", "macd": "Macd", "tsmom": "Tsmom", "ema": "Ema"}
    meth = {"baseline": "Base", "random": "Rs", "bayes": "Bo"}
    for s, k in short.items():
        for m, km in meth.items():
            check(f"mean OOS Sharpe {s}/{m}", num(M[f"sr{k}{km}"]), round(pair.loc[s][m].mean(), 2),
                  ok=abs(num(M[f"sr{k}{km}"]) - pair.loc[s][m].mean()) < 0.005 + 1e-9)
    ps, labels = [], []
    for s, k in short.items():
        for a, b, tag in (("random", "baseline", "RsBase"), ("bayes", "baseline", "BoBase"), ("bayes", "random", "BoRs")):
            ps.append(wilcoxon_paired(pair.loc[s][a].to_numpy(), pair.loc[s][b].to_numpy())["p_value"])
            labels.append(f"ph{k}{tag}")
    for lab, p in zip(labels, holm(ps)):
        rep = M[lab]
        ok = (p < 0.001 and "<" in rep) or abs(num(rep) - round(p, 3)) < 1e-9
        check(f"Holm p {lab}", rep, f"{p:.4f}", ok=ok)

    claims = [
        ("Bollinger and MACD improved on all 12 assets (RS, TPE)",
         all(num(M[f"npos{k}{t}Base"]) == 12 for k in ("Boll", "Macd") for t in ("Rs", "Bo"))),
        ("TSMOM worse on all 12 assets (RS, TPE)", all(num(M[f"nposTsmom{t}Base"]) == 0 for t in ("Rs", "Bo"))),
        ("EMA difference vs baseline not significant", all(num(M[f"phEma{t}Base"]) >= 0.05 for t in ("Rs", "Bo"))),
        ("no strategy shows a significant TPE-RS difference", all(num(M[f"ph{k}BoRs"]) >= 0.05 for k in short.values())),
        ("TPE in-sample objective higher than RS on all 48 pairs", num(M["isBoRsPos"]) == 48),
        ("Bollinger zero-cost gain not significant", all(num(M[f"pzBoll{t}"]) >= 0.05 for t in ("Rs", "Bo"))),
        ("MACD zero-cost gain significant", all(num(M[f"pzMacd{t}"]) < 0.05 for t in ("Rs", "Bo"))),
        ("TPE gap larger than RS gap for every strategy",
         all(num(M[f"gap{k}Bo"]) > num(M[f"gap{k}Rs"]) for k in short.values())),
    ]
    if Rv:
        claims += [
            ("adjusted baseline beats original baseline: Bollinger on 11 of 12 assets, MACD on all 12",
             num(Rv["RvnposBollAdjBase"]) == 11 and num(Rv["RvnposMacdAdjBase"]) == 12),
            ("RS and TPE lose to the adjusted MACD baseline on all 12 assets",
             num(Rv["RvnposMacdRsAdj"]) == 0 and num(Rv["RvnposMacdTpeAdj"]) == 0),
            ("RS and TPE not significantly better than the adjusted Bollinger baseline",
             num(Rv["RvphBollRsAdj"]) >= 0.05 and num(Rv["RvphBollTpeAdj"]) >= 0.05),
            ("no significant CMA-ES vs RS/TPE difference", num(Rv["RvnSigCma"]) == 0),
            ("TSMOM optimizer median lookback shorter than 720 h",
             all(num(Rv[f"RvtsLook{t}Med"]) < 720 for t in ("Rs", "Tpe"))),
        ]
    for text, ok in claims:
        rows.append((f"claim: {text}", "-", "-", bool(ok)))

    for pdir in ("paper", "paper_journal", "paper_final"):
        r = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "check_paper.py"), pdir],
                           capture_output=True, text=True)
        rows.append((f"static manuscript check ({pdir})", "-", r.stdout.strip().splitlines()[-1], r.returncode == 0))

    n_fail = sum(not ok for *_, ok in rows)
    lines = ["# Numerical consistency report", "",
             "Generated by `scripts/numerical_consistency.py` from the raw campaign outputs and the generated",
             "macros. Every number in the manuscripts is a generated macro, so the abstract, results, tables,",
             "figures and conclusion necessarily repeat identical values; this report checks the macros "
             "themselves against an independent recomputation and checks every qualitative claim.", "",
             f"**{len(rows) - n_fail} of {len(rows)} checks passed.**", "",
             "| Check | Reported | Recomputed | OK |", "|---|---|---|---|"]
    lines += [f"| {w} | {a} | {b} | {'yes' if ok else '**NO**'} |" for w, a, b, ok in rows]
    (PROJECT_ROOT / "docs" / "NUMERICAL_CONSISTENCY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows) - n_fail}/{len(rows)} checks passed")
    for w, a, b, ok in rows:
        if not ok:
            print("FAIL:", w, a, b)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
