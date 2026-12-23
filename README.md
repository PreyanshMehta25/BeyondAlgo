# BeyondAlgo

Auditable parameter optimization of human-defined cryptocurrency trading strategies.

BeyondAlgo compares unchanged human-defined baselines, Random Search and Bayesian Optimization
(TPE) for four long/flat strategies (Bollinger mean reversion, MACD, time-series momentum, EMA
crossover) on 12 Binance USDT pairs under identical rolling walk-forward conditions, with 30
optimizer seeds. Every experiment's artifacts are hashed into a Merkle root that is anchored on a
**local** Ethereum development chain (Ganache) and independently verified.

## Layout
```
configs/                 experiment configurations (main campaign + pipeline pilot)
data/                    raw 1-minute CSVs (not versioned) and processed/ hourly bars + data_manifest.json
src/beyondalgo/
  data/                  loading, validation, resampling, SHA-256 provenance
  strategies/            indicators (numba, causal) and the four rules (common interface)
  backtest/              next-open execution engine, exact cost accounting, metrics, trade logs
  optimization/          Random Search / TPE in one Optuna loop, deterministic seeds
  validation/            rolling walk-forward folds
  experiments/           tasks, campaign runner, manifests
  stats/                 Wilcoxon/Holm, stationary bootstrap, DSR, PBO (CSCV), analysis
  audit/                 Merkle tree, Ganache/Web3 client, audit pipeline, verifier
blockchain/              ExperimentAnchor.sol, deterministic solc-js build, chain launcher
scripts/                 prepare_data, run_campaign, verify_audit, check_reproducibility,
                         analyze, verify_references, check_paper
tests/                   78 automated tests (pytest)
results/runs/<id>/       campaign outputs, audit manifests, receipts (positions.parquet not versioned)
results/analysis/<id>/   statistics, verification and reproducibility reports, provenance
paper/                   IEEE conference LaTeX manuscript (IEEEtran)
docs/                    pre-registration, reviewer report, publication-readiness assessment
```

## Reproduction
See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the step-by-step guide to verifying the paper (audit check without a chain: `python scripts/verify_offline.py`).

Requirements: Python >= 3.11, Node.js >= 18 (local chain only), git.

```bash
pip install -e .[test]
```

```bash
cd blockchain && npm ci && node compile.js && cd ..
```

```bash
python scripts/prepare_data.py
```

```bash
python -m pytest -q
```

```bash
python scripts/run_campaign.py --config configs/experiment_main.yaml
```

The runner is resumable (`--resume <campaign_id>`, optionally `--only strategy:ASSET ...`); completed
experiments are skipped, interrupted partial outputs are preserved under `interrupted/`, never
overwritten. Then:

```bash
python scripts/verify_audit.py results/runs/<campaign_id> --out results/analysis/<campaign_id>/audit_verification.json
```

```bash
python scripts/check_reproducibility.py results/runs/<campaign_id>
```

```bash
python scripts/analyze.py results/runs/<campaign_id>
```

`analyze.py` writes every number used in the paper to `paper/numbers.tex` (LaTeX macros), the
tables to `paper/tables/` and the figures to `paper/figures/`.

### Campaigns with a pre-execution plan (revision campaigns)
```bash
python scripts/run_campaign.py --config configs/revision_benchmarks.yaml --plan-only
```
Commit the new `results/runs/<id>/` (it holds the anchored `campaign_plan/`), then execute:
```bash
python scripts/run_campaign.py --config configs/revision_benchmarks.yaml --resume <id>
```
```bash
python scripts/reconcile_campaign.py results/runs/<id>
```

### Full regeneration of the paper's numbers, tables and figures
```bash
python scripts/analyze.py results/runs/20261103T120734Z_3d181adf
```
```bash
python scripts/analyze.py results/runs/20261103T150235Z_5e0f77e4 --prefix Dly
```
```bash
python scripts/cross_frequency.py results/runs/20261103T120734Z_3d181adf results/runs/20261103T150235Z_5e0f77e4 --paper-dir paper
```
```bash
python scripts/revision_analysis.py --hourly results/runs/20261103T120734Z_3d181adf --bench results/runs/20261103T175705Z_2548731d --c010 results/runs/20261103T175735Z_a1514b7d --c005 results/runs/20261103T175745Z_5a514448
```
```bash
python scripts/numerical_consistency.py
```

Audit-only helpers: `scripts/artifact_count_audit.py`, `scripts/export_commitments.py`
(hash-only commitment file for external timestamping; nothing is sent), and
`scripts/check_reproducibility.py <run> --random 12 --seed 2026` (seeded random re-execution).

## Campaigns
| Campaign | Config | Role |
|---|---|---|
| `20261103T120734Z_3d181adf` | `experiment_main.yaml` | primary, hourly |
| `20261103T150235Z_5e0f77e4` | `experiment_daily.yaml` | robustness, daily bars |
| `20261103T175705Z_2548731d` | `revision_benchmarks.yaml` | adjusted/center/grid benchmarks, CMA-ES |
| `20261103T175735Z_a1514b7d` | `revision_cost_010.yaml` | cost 0.10% per side |
| `20261103T175745Z_5a514448` | `revision_cost_005.yaml` | cost 0.05% per side |
| `20261124T145334Z_64e59302` | `expanded_space.yaml` | follow-up: expanded search spaces (Bollinger, MACD, EMA) |

See `results/analysis/20261103T120734Z_3d181adf/campaign_provenance.md` for the primary campaign's
execution history (interruptions, commits per session), and `docs/` for pre-registrations, the
trust model and all audit reports.

## Local-only blockchain
The audit layer uses Ganache (chain id 1337, persistent DB in `blockchain/chaindb/`) on 127.0.0.1.
The client refuses non-loopback RPC URLs and other chain ids. No testnet, mainnet, RPC provider,
wallet funding or real cryptocurrency is involved.
