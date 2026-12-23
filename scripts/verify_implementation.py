
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from beyondalgo.config import PROJECT_ROOT, load_config

RUNS = {"20261103T120734Z_3d181adf": "primary", "20261103T150235Z_5e0f77e4": "daily",
        "20261103T175705Z_2548731d": "benchmarks", "20261103T175735Z_a1514b7d": "cost010",
        "20261103T175745Z_5a514448": "cost005"}
STRATS = ["bollinger", "macd", "tsmom", "ema"]
FOLDS = 17


def load_prices(cfg, asset: str) -> pd.DataFrame:
    d = PROJECT_ROOT / cfg.data.processed_dir
    f = d / f"{asset}_USDT_{cfg.data.bar}.parquet"
    return pd.read_parquet(f)


def test_windows(index: pd.DatetimeIndex, cfg) -> list[tuple[int, int]]:
    starts = pd.date_range("2020-01-01", periods=FOLDS + 1, freq="3MS", tz="UTC")
    out = []
    for a, b in zip(starts[:-1], starts[1:]):
        i0 = int(index.searchsorted(a))
        i1 = int(index.searchsorted(b))
        out.append((i0, i1))
    return out


def eq1(h: np.ndarray, g: np.ndarray, c: float, wins: list[tuple[int, int]], reset: bool = True):
    h = h.astype(float)
    prev = np.r_[0.0, h[:-1]]
    x = np.zeros_like(h)
    if reset:
        for s, e in wins:
            prev[s] = 0.0
            x[e - 1] = h[e - 1]
    else:
        x[-1] = h[-1]
    charges = np.abs(h - prev).sum() + x.sum()
    return (1 - c * np.abs(h - prev)) * (1 + h * g) * (1 - c * x) - 1, charges


def sharpe(r: np.ndarray, k: float) -> float:
    s = r.std(ddof=1)
    return float(r.mean() / s * math.sqrt(k)) if s > 0 else 0.0


def to_daily(r: np.ndarray, idx: pd.DatetimeIndex) -> pd.Series:
    lr = pd.Series(np.log1p(r), index=idx)
    return np.expm1(lr.groupby(lr.index.floor("D")).sum())


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def wilcox(a, b):
    d = np.asarray(a) - np.asarray(b)
    if np.all(d == 0):
        return float(np.median(d)), 1.0
    return float(np.median(d)), float(stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue)


def check_returns(rid: str) -> dict:
    run = PROJECT_ROOT / "results/runs" / rid
    cfg = load_config(run / "config_snapshot.yaml")
    c = cfg.backtest.commission_per_side + cfg.backtest.slippage_per_side
    k = float(cfg.backtest.periods_per_year)
    alt = 365.0 if k > 400 else 8760.0
    res = {"runs": 0, "max_sharpe_err": 0.0, "max_daily_err": 0.0, "cost_mismatch": 0, "trades": 0,
           "max_trade_err": 0.0, "date_sets": set(), "ppy": k, "ratio_alt": None, "n_bars": set()}
    prices = {}
    for d in sorted((run / "experiments").iterdir()):
        s, a = d.name.split("_", 1)
        if a not in prices:
            px = load_prices(cfg, a)
            o = px["open"].to_numpy(float)
            end = np.r_[o[1:], px["close"].to_numpy(float)[-1]]
            wins = test_windows(px.index, cfg)
            s0, s1 = wins[0][0], wins[-1][1]
            prices[a] = (px.index[s0:s1], end[s0:s1] / o[s0:s1] - 1, [(x - s0, y - s0) for x, y in wins])
        idx, g, wins = prices[a]
        met = pd.read_parquet(d / "oos_metrics.parquet")
        pos = pd.read_parquet(d / "positions.parquet")
        dly = pd.read_parquet(d / "oos_daily.parquet")
        for (m, seed), p in pos.groupby(["method", "seed"]):
            h = p.sort_values("t")["h"].to_numpy()
            assert h.size == g.size, (rid, d.name, m, seed, h.size, g.size)
            r, charges = eq1(h, g, c, wins)
            mm = met[(met.method == m) & (met.seed == seed)]
            row = mm[mm.budget == mm.budget.max()].iloc[0]
            sr = sharpe(r, k)
            res["max_sharpe_err"] = max(res["max_sharpe_err"], abs(sr - row.sharpe))
            if res["ratio_alt"] is None and abs(row.sharpe) > 0.1:
                res["ratio_alt"] = float(row.sharpe / sharpe(r, alt))
            if charges != 2 * row.n_trades:
                res["cost_mismatch"] += 1
            dd = dly[(dly.method == m) & (dly.seed == seed)]
            dd = dd[dd.budget == dd.budget.max()].set_index("date")["ret"]
            mine = to_daily(r, idx)
            res["max_daily_err"] = max(res["max_daily_err"], float((mine - dd.reindex(mine.index)).abs().max()))
            res["date_sets"].add((len(dd), str(dd.index.min()), str(dd.index.max())))
            res["n_bars"].add(int(h.size))
            res["runs"] += 1
        tr = pd.read_parquet(d / "trades.parquet")
        err = ((1 + tr.gross_return) * (1 - c) ** 2 - 1 - tr.net_return).abs().max()
        res["trades"] += len(tr)
        res["max_trade_err"] = max(res["max_trade_err"], float(err))
    res["date_sets"] = sorted(res["date_sets"])
    res["n_bars"] = sorted(res["n_bars"])
    return res


def check_grid(cfg_path: Path) -> dict:
    cfg = load_config(cfg_path)
    step = pd.Timedelta(cfg.data.bar.replace("1d", "1D"))
    out = {"assets": 0, "gaps": 0, "filled": [], "bad_filled": 0, "outage_blocks": 0, "outage_err": 0.0}
    for a in cfg.data.assets:
        px = load_prices(cfg, a)
        out["assets"] += 1
        out["gaps"] += int((px.index.to_series().diff().dropna() != step).sum())
        f = px["filled"].to_numpy().astype(bool)
        out["filled"].append(int(f.sum()))
        o, h_, l_, cl, v = (px[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        prev_close = np.r_[np.nan, cl[:-1]]
        ok = (o[f] == prev_close[f]) & (h_[f] == o[f]) & (l_[f] == o[f]) & (cl[f] == o[f]) & (v[f] == 0)
        out["bad_filled"] += int((~ok).sum())
        end = np.r_[o[1:], cl[-1]]
        i = 0
        while i < len(f):
            if f[i]:
                j = i
                while j < len(f) and f[j]:
                    j += 1
                if i >= 1 and j < len(f):
                    growth = np.prod(end[i - 1:j] / o[i - 1:j])
                    out["outage_err"] = max(out["outage_err"], abs(growth - o[j] / o[i - 1]))
                    out["outage_blocks"] += 1
                i = j
            else:
                i += 1
    out["filled_min"], out["filled_max"] = min(out["filled"]), max(out["filled"])
    del out["filled"]
    return out


def pair_means(rid: str, methods: list[str], seeds=None) -> pd.DataFrame:
    rows = []
    for d in sorted((PROJECT_ROOT / "results/runs" / rid / "experiments").iterdir()):
        s, a = d.name.split("_", 1)
        m = pd.read_parquet(d / "oos_metrics.parquet")
        m = m[m.groupby(["method", "seed"]).budget.transform("max") == m.budget]
        for meth in methods:
            x = m[m.method == meth]
            if seeds is not None and meth not in ("baseline", "adjusted"):
                x = x[x.seed.isin(seeds)]
            rows.append({"strategy": s, "asset": a, "method": meth, "sharpe": x.sharpe.mean(), "n": len(x)})
    return pd.DataFrame(rows).pivot_table(index=["strategy", "asset"], columns="method", values="sharpe")


def family(P: pd.DataFrame, comps, stored: pd.DataFrame) -> dict:
    rows = []
    for s in STRATS:
        g = P.loc[s]
        assert len(g) == 12 and g.notna().all().all()
        for a, b, name in comps:
            md, p = wilcox(g[a], g[b])
            rows.append((s, name, md, p))
    adj = holm([r[3] for r in rows])
    st = stored.set_index(["strategy", "comparison"])
    e_md = max(abs(r[2] - st.loc[(r[0], r[1]), "median_diff"]) for r in rows)
    e_p = max(abs(a - st.loc[(r[0], r[1]), "p_holm"]) for r, a in zip(rows, adj))
    return {"tests": len(rows), "max_median_err": float(e_md), "max_p_err": float(e_p)}


def check_tests() -> dict:
    A = PROJECT_ROOT / "results/analysis"
    H, B = "20261103T120734Z_3d181adf", "20261103T175705Z_2548731d"
    out = {}
    PH = pair_means(H, ["baseline", "random", "bayes"])
    prim = pd.read_csv(A / H / "paired_tests.csv")
    prim = prim[prim.strategy.isin(STRATS)].copy()
    prim["comparison"] = prim.comparison.replace({"RS - Baseline": "RS-Base", "BO - Baseline": "TPE-Base",
                                                  "BO - RS": "TPE-RS"})
    out["A_textbook"] = family(PH, [("random", "baseline", "RS-Base"), ("bayes", "baseline", "TPE-Base"),
                                    ("bayes", "random", "TPE-RS")], prim)
    PB = pair_means(B, ["adjusted", "cmaes"])
    P10 = pair_means(H, ["random", "bayes"], seeds=range(10)).add_suffix("10")
    P = pd.concat([PH, PB, P10], axis=1)
    out["B_adjusted"] = family(P, [("adjusted", "baseline", "Adj-Base"), ("random", "adjusted", "RS-Adj"),
                                   ("bayes", "adjusted", "TPE-Adj")], pd.read_csv(A / "revision/family_B_adjusted_tests.csv"))
    out["D_cmaes"] = family(P, [("cmaes", "random10", "CMA-RS"), ("cmaes", "bayes10", "CMA-TPE")],
                            pd.read_csv(A / "revision/family_D_cmaes_tests.csv"))
    famC = pd.read_csv(A / "revision/family_C_cost_tests.csv")
    for rid, lev in [("20261103T175745Z_5a514448", 0.05), ("20261103T175735Z_a1514b7d", 0.10)]:
        Pc = pair_means(rid, ["baseline", "random", "bayes"], seeds=range(10))
        out[f"C_cost_{lev:.2f}"] = family(Pc, [("random", "baseline", "RS-Base"), ("bayes", "baseline", "TPE-Base")],
                                          famC[np.isclose(famC.cost, lev)])
    cfg = load_config(PROJECT_ROOT / "results/runs" / H / "config_snapshot.yaml")
    c = cfg.backtest.commission_per_side + cfg.backtest.slippage_per_side
    bh = {}
    for a in cfg.data.assets:
        px = load_prices(cfg, a)
        o = px["open"].to_numpy(float)
        end = np.r_[o[1:], px["close"].to_numpy(float)[-1]]
        wins = test_windows(px.index, cfg)
        s0, s1 = wins[0][0], wins[-1][1]
        g = end[s0:s1] / o[s0:s1] - 1
        h = np.ones(s1 - s0)
        h[0] = 0 
        r, _ = eq1(h, g, c, [(0, s1 - s0)])
        bh[a] = sharpe(to_daily(r, px.index[s0:s1]).to_numpy(), 365)
    stored_bh = pd.read_csv(A / "revision/buy_and_hold.csv").set_index("asset").bh_sharpe_daily
    out["E_bh_sharpe_err"] = float(max(abs(bh[a] - stored_bh[a]) for a in bh))
    rows = []
    for d in sorted((PROJECT_ROOT / "results/runs" / H / "experiments").iterdir()):
        s, a = d.name.split("_", 1)
        x = pd.read_parquet(d / "oos_daily.parquet")
        x = x[(x.budget == 0) | (x.budget == 100)]
        sd = x.groupby(["method", "seed"]).ret.agg(lambda r: sharpe(r.to_numpy(), 365))
        for meth in ("baseline", "random", "bayes"):
            rows.append({"strategy": s, "asset": a, "method": meth, "v": sd.loc[meth].mean()})
    PE = pd.DataFrame(rows).pivot_table(index=["strategy", "asset"], columns="method", values="v")
    PE["bh"] = [bh[a] for a in PE.index.get_level_values("asset")]
    out["E_buy_hold"] = family(PE, [("baseline", "bh", "Base-BH"), ("random", "bh", "RS-BH"),
                                    ("bayes", "bh", "TPE-BH")], pd.read_csv(A / "revision/family_E_buy_hold_tests.csv"))
    return out


def sha256_file(p: Path, cache: dict) -> str:
    if p not in cache:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        cache[p] = h.hexdigest()
    return cache[p]


def merkle_root(leaves: list[bytes]) -> bytes:
    level = leaves
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level) - 1, 2):
            a, b = sorted((level[i], level[i + 1]))
            nxt.append(hashlib.sha256(b"\x01" + a + b).digest())
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    return level[0]


def check_audit() -> dict:
    com = json.loads((PROJECT_ROOT / "commitments/commitments.json").read_text())
    cache: dict = {}
    out = {"units": 0, "leaves": 0, "root_ok": 0, "count_ok": 0, "files_hashed_ok": 0, "files_missing": 0,
           "file_mismatch": 0, "leaf_mismatch": 0, "manifest_hash_ok": 0, "per_campaign": {}}
    for camp in com["campaigns"]:
        cid = camp.get("campaign_id") or camp["anchored_units"][0]["label"].split("/")[0]
        n_u = n_l = 0
        for u in camp["anchored_units"]:
            mf = PROJECT_ROOT / "results/runs" / cid / u["unit"] / "audit" / "audit_manifest.json"
            raw = mf.read_bytes()
            man = json.loads(raw)
            leaves = []
            for art in man["artifacts"]:
                leaf = hashlib.sha256(b"\x00" + art["path"].encode() + b"\x00" + bytes.fromhex(art["sha256"])).digest()
                if leaf.hex() != art["leaf"]:
                    out["leaf_mismatch"] += 1
                leaves.append(leaf)
                p = PROJECT_ROOT / art["path"]
                if p.exists():
                    if sha256_file(p, cache) == art["sha256"]:
                        out["files_hashed_ok"] += 1
                    else:
                        out["file_mismatch"] += 1
                else:
                    out["files_missing"] += 1
            root = "0x" + merkle_root(leaves).hex()
            out["root_ok"] += int(root == u["merkle_root"] == man["merkle_root"])
            out["count_ok"] += int(len(leaves) == u["leaf_count"] == man["leaf_count"])
            mh = "0x" + hashlib.sha256(json.dumps(man, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            out["manifest_hash_ok"] += int(mh == u["manifest_sha256"])
            n_u += 1
            n_l += len(leaves)
        out["per_campaign"][cid] = {"units": n_u, "leaves": n_l}
        out["units"] += n_u
        out["leaves"] += n_l
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", default="paper_final")
    ap.add_argument("--audit-only", action="store_true", help="recompute V6 only, reuse the other stored checks")
    ap.add_argument("--tables-only", action="store_true", help="rewrite the LaTeX table and macros from the stored JSON")
    a = ap.parse_args()
    paper = PROJECT_ROOT / a.paper_dir
    out_dir = PROJECT_ROOT / "results/analysis/verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.tables_only:
        R = json.loads((out_dir / "verification.json").read_text(encoding="utf-8"))
        write_outputs(R, paper)
        return
    if a.audit_only:
        R = json.loads((out_dir / "verification.json").read_text(encoding="utf-8"))
        R["V6"] = check_audit()
        (out_dir / "verification.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
        write_outputs(R, paper)
        print(json.dumps(R["V6"], indent=1))
        return
    R: dict = {}
    R["V1"] = {RUNS[r]: check_returns(r) for r in RUNS}
    R["V2"] = {"hourly": check_grid(PROJECT_ROOT / "results/runs/20261103T120734Z_3d181adf/config_snapshot.yaml"),
               "daily": check_grid(PROJECT_ROOT / "results/runs/20261103T150235Z_5e0f77e4/config_snapshot.yaml")}
    R["V4"] = check_tests()
    R["V5"] = continuous_check()
    R["V6"] = check_audit()
    (out_dir / "verification.json").write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
    write_outputs(R, paper)
    print(json.dumps(R, indent=1, default=str)[:6000])


def continuous_check() -> dict:
    import importlib.util
    spec = importlib.util.spec_from_file_location("sx", PROJECT_ROOT / "scripts/supplement_extra.py")
    sx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sx)
    from beyondalgo.experiments.tasks import asset_context
    from beyondalgo.strategies import get_strategy
    from beyondalgo.strategies.benchmarks import benchmark
    from beyondalgo.validation.walkforward import make_folds
    stored_cp = pd.read_csv(PROJECT_ROOT / "results/analysis/supplement_extra/continuous_positions.csv")
    out = {"runs": 0, "bars_differing_off_boundary": 0, "bars_differing_on_boundary": 0, "max_cont_err": 0.0,
           "off_boundary_non_bollinger": 0}
    for rid, methods in [("20261103T120734Z_3d181adf", ["baseline", "random", "bayes"]),
                         ("20261103T175705Z_2548731d", ["adjusted"])]:
        run = PROJECT_ROOT / "results/runs" / rid
        cfg = load_config(run / "config_snapshot.yaml")
        c = cfg.backtest.commission_per_side + cfg.backtest.slippage_per_side
        for d in sorted((run / "experiments").iterdir()):
            sname, asset = d.name.split("_", 1)
            sel = pd.read_parquet(d / "selections.parquet")
            pos = pd.read_parquet(d / "positions.parquet")
            market, cache = asset_context(cfg, asset)
            folds = make_folds(cfg.walk_forward, market.index, get_strategy(sname, cfg.data.bar).max_lookback)
            s0, s1 = folds[0].test_slice[0], folds[-1].test_slice[1]
            px = load_prices(cfg, asset)
            o = px["open"].to_numpy(float)
            end = np.r_[o[1:], px["close"].to_numpy(float)[-1]]
            g = end[s0:s1] / o[s0:s1] - 1
            wins = [(f.test_slice[0] - s0, f.test_slice[1] - s0) for f in folds]
            starts = np.zeros(s1 - s0, bool)
            starts[[w[0] for w in wins]] = True
            pcols = [k for k in sel.columns if k.startswith("p_")]
            for (m, seed), x in sel.groupby(["method", "seed"]):
                if m not in methods:
                    continue
                x = x[x.budget == x.budget.max()].sort_values("fold")
                strat = benchmark(sname, m)[0] if m in ("baseline", "adjusted") else get_strategy(sname, cfg.data.bar)
                params = [{k[2:]: r[k] for k in pcols if pd.notna(r[k])} for _, r in x.iterrows()]
                hc = sx.holdings(strat, cache, params, folds, True).astype(int)
                hs = pos[(pos.method == m) & (pos.seed == seed)].sort_values("t")["h"].to_numpy().astype(int)
                diff = hc != hs
                out["bars_differing_off_boundary"] += int((diff & ~starts).sum())
                out["bars_differing_on_boundary"] += int((diff & starts).sum())
                if sname != "bollinger":
                    out["off_boundary_non_bollinger"] += int((diff & ~starts).sum())
                r, _ = eq1(hc, g, c, wins, reset=False)
                sc = stored_cp[(stored_cp.strategy == sname) & (stored_cp.asset == asset) & (stored_cp.method == m)
                               & (stored_cp.seed == seed)].sharpe_continuous.iloc[0]
                out["max_cont_err"] = max(out["max_cont_err"], abs(sharpe(r, cfg.backtest.periods_per_year) - sc))
                out["runs"] += 1
    return out


def write_outputs(R: dict, paper: Path) -> None:
    v1 = R["V1"]
    runs = sum(x["runs"] for x in v1.values())
    trades = sum(x["trades"] for x in v1.values())
    e_sr = max(x["max_sharpe_err"] for x in v1.values())
    e_d = max(x["max_daily_err"] for x in v1.values())
    e_t = max(x["max_trade_err"] for x in v1.values())
    cm = sum(x["cost_mismatch"] for x in v1.values())
    v2h, v2d = R["V2"]["hourly"], R["V2"]["daily"]
    v4 = R["V4"]
    fam = {k: v for k, v in v4.items() if isinstance(v, dict)}
    ntests = sum(v["tests"] for v in fam.values())
    e_p = max(v["max_p_err"] for v in fam.values())
    e_md = max(v["max_median_err"] for v in fam.values())
    v5, v6 = R["V5"], R["V6"]
    dates = sorted({ds for x in v1.values() for ds in map(tuple, x["date_sets"])})

    def sci(x):
        return "0" if x == 0 else f"{x:.0e}".replace("e-0", "e-").replace("e-", r"\times10^{-") + "}"

    rows = [
        ("Metrics", r"Equation~(1) rebuilt from stored holdings and prices",
         f"{runs:,} OOS series, 5 campaigns", rf"Sharpe: max $|\Delta|={sci(e_sr)}$; daily returns: ${sci(e_d)}$"),
        ("Costs", "Two one-way costs per round trip", f"{runs:,} OOS series",
         f"cost charges $=2\\times$ round trips in {runs - cm:,} of {runs:,} OOS series"),
        ("Costs", r"Trade log: net $=(1+\text{gross})(1-c)^2-1$", f"{trades:,} trades", rf"max $|\Delta|={sci(e_t)}$"),
        ("Execution", "Complete time grid (no missing bars)", "12 assets, hourly and daily",
         f"{v2h['gaps'] + v2d['gaps']} gaps"),
        ("Execution", "Outage bars flat at previous close, zero volume", (f"{v2h['filled_min']} per asset (hourly)" if v2h["filled_min"] == v2h["filled_max"] else f"{v2h['filled_min']}--{v2h['filled_max']} per asset (hourly)"),
         f"{v2h['bad_filled'] + v2d['bad_filled']} violations"),
        ("Execution", "Position through an outage earns last real price to next open", f"{v2h['outage_blocks']} outage periods (12 assets)",
         rf"max $|\Delta|={sci(v2h['outage_err'])}$"),
        ("Metrics", r"Hourly Sharpe uses $\sqrt{8760}$, daily $\sqrt{365}$", "all OOS series and buy-and-hold",
         rf"reproduced exactly; a $\sqrt{{365}}$ factor would be off by $\sqrt{{8760/365}}=4.90$; buy-and-hold: $|\Delta|={sci(v4['E_bh_sharpe_err'])}$"),
        ("Metrics", "Same OOS dates for every method and campaign", f"{runs:,} OOS series",
         (f"one date set: {dates[0][0]:,} days, {dates[0][1][:10]} to {dates[0][2][:10]}" if len(dates) == 1 else f"{len(dates)} date sets")),
        ("Metrics", "Pair values, Wilcoxon and Holm of all test families", f"{ntests} tests, 6 families",
         rf"median: ${sci(e_md)}$; Holm $p$: ${sci(e_p)}$"),
        ("Continuous$^\\ast$", "Continuous holdings differ only where the boundary treatment differs", f"{v5['runs']:,} OOS series",
         f"{v5['off_boundary_non_bollinger']:,} bars elsewhere for MACD, TSMOM, EMA; "
         f"{v5['bars_differing_off_boundary'] - v5['off_boundary_non_bollinger']:,} for Bollinger (carried state); "
         f"{v5['bars_differing_on_boundary']:,} at starts"),
        ("Continuous$^\\ast$", "Continuous Sharpe recomputes from those holdings", f"{v5['runs']:,} OOS series", rf"max $|\Delta|={sci(v5['max_cont_err'])}$"),
        ("Audit", "Leaves, roots, counts and manifest hashes recomputed", f"{v6['units']} roots, {v6['leaves']:,} leaves",
         f"{v6['root_ok']}/{v6['units']} roots, {v6['manifest_hash_ok']}/{v6['units']} manifests match"),
        ("Audit", "Committed files re-hashed", f"{v6['files_hashed_ok'] + v6['file_mismatch']:,} file commitments",
         f"{v6['file_mismatch']} mismatches, {v6['files_missing']} not present"),
    ]
    (paper / "tables/cp_verification.tex").write_text(
        "\n".join(" & ".join(r) + r" \\" for r in rows) + "\n", encoding="utf-8")
    mac = {"VfRuns": f"{runs:,}", "VfTrades": f"{trades:,}", "VfTests": str(ntests), "VfRoots": str(v6["units"]),
           "VfLeaves": f"{v6['leaves']:,}", "VfRootsOk": str(v6["root_ok"]), "VfCostOk": f"{runs - cm:,}",
           "VfOutageBlocks": str(v2h["outage_blocks"])}
    (paper / "numbers_vf.tex").write_text("% generated by scripts/verify_implementation.py -- do not edit\n"
                                          + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()),
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
