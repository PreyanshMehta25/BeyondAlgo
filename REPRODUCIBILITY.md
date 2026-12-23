# Reproducing "Calibrate Before You Optimize"

This guide lets a reader check every reported result without contacting the author. It has three
levels. Each level needs more inputs than the one before it.

| Level | What you check | Needs | Time |
|---|---|---|---|
| A | The committed outputs match the published Merkle roots (tamper evidence) | this repository | minutes |
| B | Every number, table and figure in the paper and supplement is regenerated from the campaign outputs | this repository + raw Binance data (not redistributed) + `positions.parquet` files | about an hour |
| C | Re-running the experiments reproduces the stored outputs bit for bit | raw Binance data | hours to days |

## 0. Environment

* Python ≥ 3.11 (the campaigns ran on Python 3.13; the exact version of every package is recorded in
  `results/runs/<id>/manifest.json` under `environment`)
* Node.js ≥ 18, needed only for the local chain (on-chain variant of level A, and level C)
* git

```bash
git clone https://github.com/PreyanshMehta25/BeyondAlgo.git
cd BeyondAlgo
pip install -e .[test]
python -m pytest -q -m "not slow and not chain"
```

## 1. What is in the repository

| Item | Location |
|---|---|
| Source code | `src/beyondalgo/` |
| Experiment configurations | `configs/experiment_main.yaml` (primary, hourly), `configs/experiment_daily.yaml`, `configs/revision_benchmarks.yaml`, `configs/revision_cost_010.yaml`, `configs/revision_cost_005.yaml` |
| Written plans (committed before execution) | `docs/PREREGISTRATION.md` (primary), `docs/PREREGISTRATION_DAILY.md` (daily), `docs/PREREGISTRATION_REVISION.md` (benchmark and cost campaigns) |
| Anchored planned-experiment manifests (benchmark and cost campaigns only) | `results/runs/<id>/campaign_plan/` |
| Data manifests (SHA-256 of every raw and processed file, validation counts) | `data/processed/data_manifest.json`, `data/processed_daily/data_manifest.json` |
| Campaign outputs, audit manifests, chain receipts | `results/runs/<id>/` |
| Hash-only export of the on-chain record | `commitments/commitments.json` (+ `.sha256`) |
| Analysis and paper-generation scripts | `scripts/` |
| Manuscript and supplement | `paper_final/` |
| Trust model of the audit layer | `docs/BLOCKCHAIN_TRUST_MODEL.md` |

### Campaigns and exact code commits

| Campaign id | Config | Plan commit | Code commit recorded in manifest | Plan anchored on chain |
|---|---|---|---|---|
| `20261103T120734Z_3d181adf` | `experiment_main.yaml` | `b2bb748` | `6d51937` | no |
| `20261103T150235Z_5e0f77e4` | `experiment_daily.yaml` | `5708e5f` | `5708e5f` | no |
| `20261103T175705Z_2548731d` | `revision_benchmarks.yaml` | `a071d1f` | `a071d1f` | yes |
| `20261103T175735Z_a1514b7d` | `revision_cost_010.yaml` | `a071d1f` | `94f5a40` | yes |
| `20261103T175745Z_5a514448` | `revision_cost_005.yaml` | `a071d1f` | `77d9d31` | yes |
| `20261124T145334Z_64e59302` | `expanded_space.yaml` (follow-up, `docs/PREREGISTRATION_EXPANDED.md`) | `bccffe7` | `bccffe7` | yes |

Each plan commit comes before (is an ancestor of) the code commit its campaign ran on. Git
timestamps are set by the author, and no plan was lodged with an external registry.

### Not in the repository

* **Raw 1-minute Binance files** (about 3.9 GB, `data/OHLCV_Binance_<ASSET>-USDT_..._1min.csv`). The
  provider's terms apply, so they are not redistributed. Their names and SHA-256 digests are listed in
  `data/processed/data_manifest.json`.
* **Processed hourly/daily parquet files**. `scripts/prepare_data.py` rebuilds them from the raw
  files, and the data manifest gives their expected digests.
* **`positions.parquet`** of each experiment (hourly holdings; large). The zero-cost re-evaluation
  and the TSMOM calendar-year analysis use them. Re-execution (level C) rebuilds them, and the audit
  manifests give their expected digests.
* **The local chain database** (`blockchain/chaindb/`). Level A checks against
  `commitments/commitments.json` instead.

## Level A: verify the audit record

Run this on any clone. No chain is needed:

```bash
python scripts/verify_offline.py
```

For every one of the 248 anchored units, the script re-hashes each committed artifact that is present,
recomputes the Merkle root and manifest hash, and compares them with `commitments/commitments.json`.
Files that are not distributed (raw data, processed bars, positions) enter through the leaf recorded
in the manifest and are reported as "not available". After they are rebuilt (levels B and C), the script re-hashes
them as well. The leaf construction is
`leaf = SHA256(0x00 || path || 0x00 || SHA256(file))` and `node = SHA256(0x01 || min(a,b) || max(a,b))`.
An unpaired node is promoted unchanged (`src/beyondalgo/audit/merkle.py`, identical to
`blockchain/contracts/ExperimentAnchor.sol`).

The author can also run the on-chain variant, which checks every root and inclusion proof against the
write-once contract:

```bash
cd blockchain && npm ci && node compile.js && cd ..
python scripts/verify_audit.py results/runs/<campaign_id>
python scripts/reconcile_campaign.py results/runs/<campaign_id>
```

`reconcile_campaign.py` works only for the three campaigns with an anchored plan.

**What a passing check means.** The files you hold are the files whose roots were recorded. It does
not show that the raw data are authentic, that the code is bug-free, that any strategy is profitable,
that no unplanned experiment was run, or when the files were created. The chain is local and
controlled by the author, so it is not an independent timestamp. See
`docs/BLOCKCHAIN_TRUST_MODEL.md`.

## Level B: regenerate the paper's numbers, tables and figures

First build the price bars from the raw data (level C, steps 1–2). Several statistics need them: the
PBO and DSR diagnostics, the buy-and-hold benchmarks and the zero-cost re-evaluation. Then run:

```bash
python scripts/analyze.py results/runs/20261103T120734Z_3d181adf --paper-dir paper_final
python scripts/analyze.py results/runs/20261103T150235Z_5e0f77e4 --paper-dir paper_final --prefix Dly --skip-dsr
python scripts/cross_frequency.py results/runs/20261103T120734Z_3d181adf results/runs/20261103T150235Z_5e0f77e4 --paper-dir paper_final
python scripts/revision_analysis.py --paper-dir paper_final --hourly results/runs/20261103T120734Z_3d181adf --bench results/runs/20261103T175705Z_2548731d --c010 results/runs/20261103T175735Z_a1514b7d --c005 results/runs/20261103T175745Z_5a514448
python scripts/final_figures.py --paper-dir paper_final
python scripts/final_numbers.py --paper-dir paper_final
python scripts/supplement_extra.py --paper-dir paper_final
python scripts/verify_implementation.py --paper-dir paper_final
python scripts/expanded_analysis.py --paper-dir paper_final   # needs verify_audit --out and reconcile_campaign for 20261124T145334Z_64e59302
python scripts/check_paper.py paper_final
python scripts/numerical_consistency.py
```

Every number in the manuscript is a LaTeX macro in `paper_final/numbers*.tex`, and every table body is
in `paper_final/tables/`. After running the commands above, `git diff paper_final/` should be empty.
The zero-cost column of the cost-sensitivity table (and Supplement Table S7) and the TSMOM calendar-year analysis
(Supplement Table S8) also need `positions.parquet`. Re-executing the tasks in level C rebuilds
these files.

## Level C: re-execute

1. Obtain Binance spot 1-minute OHLCV data for the 12 USDT pairs (BTC ETH BNB LTC NEO QTUM ADA XRP EOS
   XLM TRX VET) covering 2018-10-01 to 2024-04-01. Save the files in `data/` under the names listed in
   `data/processed/data_manifest.json`. If your files have the same SHA-256 digests as the manifest,
   your input is identical to ours. If they come from another export with a different format, the
   digests will differ, and results are then expected to agree only approximately.
2. Build the bars and check them against the manifest:
   ```bash
   python scripts/prepare_data.py --config configs/experiment_main.yaml
   python scripts/prepare_data.py --config configs/experiment_daily.yaml
   ```
3. Re-execute stored tasks and compare every value for exact equality:
   ```bash
   python scripts/check_reproducibility.py results/runs/20261103T120734Z_3d181adf --random 12 --seed 2026
   ```
   Or re-run a whole campaign, which takes many CPU hours:
   ```bash
   python scripts/run_campaign.py --config configs/experiment_main.yaml
   ```
4. Run level B. It now also covers the analyses based on `positions.parquet`.

## Known limitations

The study has 12 correlated, surviving assets over one period (2019–2024). Read the inference
accordingly (paper, Section "Threats to Validity").
