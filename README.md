# Intelligent Query Routing and Index Recommendation for Tiered Time-Series Databases

A lightweight learned router that decides, **for every query**, whether a row store (hot tier) or a
column store (cold tier) will answer it faster, plus an index advisor that accepts an index only
when its query benefit outweighs its measured write cost.

- **Hot tier:** PostgreSQL 16 + TimescaleDB, holding the recent window of data
- **Cold tier:** DuckDB over ZSTD-compressed Parquet, holding the full history
- **Router:** 19 features read from the SQL syntax tree (no database access) feed two LightGBM
  regressors that predict the latency on each tier; the query goes to the tier predicted faster
- **Index advisor:** scores candidate partial indexes on the hot tier by decayed query benefit
  against measured ingest slowdown

The common alternative, a *static recency rule* ("recent data → hot tier"), looks only at the age
of the data. This project measures how much better a query-aware choice is, and where it is not.

## Key results

All numbers come from one final run of the whole pipeline on the TSBS DevOps benchmark
(309 routable test queries, 5 model seeds). The latency ratio is total latency divided by that of a
perfect oracle that always picks the faster tier (1.0 is ideal).

| Result | Value |
|---|---|
| Router latency ratio, fixed test split | **1.17** (static recency rule 3.40; strongest fixed rules 1.21–1.23) |
| Router latency ratio, 10 re-drawn splits | **1.12 ± 0.02**, the steadiest of all policies |
| Routing decision time | 0.81 ms median uncached, 0.056 ms cached by query template |
| Slowdown during an incident-driven workload shift | **+2%** for the router vs +39% for the static rule |
| Index advisor | all three candidate indexes rejected: 8–35% ingest slowdown for no net gain |
| Measurement quality | 2,066 routable queries timed on both tiers, 0 result mismatches between engines |

Honest limits: the router's lead over the strongest fixed rules is narrow, it does not beat a
direct classifier, and it must be fine-tuned on each new dataset (zero-shot transfer to TPC-H and
London smart-meter data is worse than the static rule). Everything ran on one laptop, one query at
a time, with generated workloads.

## How it works

```
SQL query ──► sqlglot parser ──► 19 features ──► LightGBM (hot)  ──► predicted T_hot ─┐
             (no DB access)                 └─► LightGBM (cold) ──► predicted T_cold ─┴─► hot if T_hot < T_cold − δ
                                                                                        else cold
Text check: simple point lookups bypass the model and go hot.
Queries that start before the hot window go cold by rule.
```

The pipeline that produces the training data and the results has ten stages: data preparation,
dataset context, query generation, query pools and splits, latency labels (every query timed on
both tiers, warm runs, median kept, results fingerprinted), loading and cleaning, models,
evaluation, drift replay with the index advisor, and cost tools (write amplification,
compression, object-storage delay).

## Repository layout

```
.
├── src/rqr/          Python package (run modules as  python -m rqr.<module>)
├── tests/            component tests C00–C13 in tiers unit/ data/ db/ e2e/ (see tests/README.md)
├── scripts/          numbered shell pipeline, env.sh, run_tests.sh, smoke_test.sh, dashboard.sh
├── config/           wslconfig.txt (WSL2 resource settings used for the experiments)
├── pyproject.toml
└── requirements.txt  pinned versions the pipeline was developed and tested with
```

Generated folders are not in the repository and are recreated by the scripts:
`data/` (datasets, several GB), `out/` (labels, models, results) and `smoke/` (smoke-test sandbox).

### Main modules (`src/rqr/`)

| Module | Role |
|---|---|
| `features.py` | 19-feature sqlglot extractor and canonical query templates |
| `querygen.py`, `querygen_other.py` | query generators for TSBS (8 shapes), London (8) and TPC-H (5), rendered for both SQL dialects |
| `harness.py`, `label.py` | measurement harness (timeouts, repeats, canary queries, result fingerprints, resume) and its CLI |
| `prep_*.py`, `synth_data.py` | dataset loading, Parquet export, hot/cold parity checks, hot-tier trim; synthetic smoke data |
| `build_pools.py`, `splits.py`, `data.py` | query pools, feature tables, train/validation/test splits, label joins |
| `models.py`, `evaluate.py` | regressors, baselines, metrics and the routing experiments |
| `candidates.py`, `drift.py`, `scheduler.py`, `measure_write_amp.py` | candidate indexes, the advisor, incident drift replay, write amplification |
| `robustness.py`, `rule_baseline.py` | re-drawn splits, transfer uncertainty, out-of-range queries; model-free rules vs the router |
| `cold_delay.py`, `cold_calibrate.py` | cold tier on simulated object storage, and the delay model checked against real HTTP reads |
| `compression_baseline.py` | TimescaleDB native compression as a single-engine baseline |
| `validate_queries.py`, `validate_features.py`, `diagnose.py`, `review_checks.py` | workload, label and feature validation; regret breakdown; read-only review checks |
| `dashboard.py` | local web dashboard: results view and an interactive routing demo |

## Requirements

- Linux (developed on Ubuntu 24.04 under WSL2; any recent Ubuntu should work). Keep the project on
  the Linux filesystem, not under `/mnt/c`, which is much slower for databases.
- PostgreSQL 16 with TimescaleDB, Go (for the TSBS data generator) and Python ≥ 3.10.
  `scripts/00_wsl_setup.sh` installs all of them.
- About 16 GB RAM and 10 GB free disk. The experiments used an Intel i7-1355U laptop with WSL2
  limited to 11 GB and 10 threads (`config/wslconfig.txt`).

## Getting started

```bash
git clone https://github.com/Amith2277/Intelligent-Query-Routing.git ~/rqr
cd ~/rqr
bash scripts/00_wsl_setup.sh     # PostgreSQL 16 + TimescaleDB, TSBS (Go), Python venv
source scripts/env.sh            # activates the venv, puts src/ on PYTHONPATH, sets the DB connection, starts PostgreSQL
bash scripts/smoke_test.sh       # 10–15 min on tiny synthetic data; must end with "SMOKE TEST PASSED"
```

`scripts/env.sh` expects the repository at `~/rqr` (as cloned above); source it in every new shell.

The scripts use a local PostgreSQL user `postgres` with password `password` by default. This is
for a throwaway local database only; set `RQR_PG_DSN` to use your own connection string.

Run long stages inside `tmux` so a closed terminal does not stop them.

## Reproducing the experiments

| Step | Command | Time (approx.) |
|---|---|---|
| 1. TSBS DevOps data (run first: it recreates the `rqr` database) | `bash scripts/01_tsbs.sh` | 25–40 min |
| 2. London smart-meter data (downloads ~760 MB) | `bash scripts/02_london.sh` | 10–20 min |
| 3. TPC-H SF1 via DuckDB's built-in generator | `bash scripts/03_tpch.sh` | 5–10 min |
| 4. Query pools and latency labels on both tiers | `bash scripts/04_labels.sh` | ~6 h, resumable |
| 5. Analysis: routing, robustness, transfer, drift, advisor | `bash scripts/05_analysis.sh` | ~1 h |

- Each data script ends with a **parity check** (row counts, entity counts, time bounds and a
  checksum, hot vs cold). Stop if it prints `Parity FAILED`.
- Labelling is resumable: re-run the same command after an interruption and finished
  measurements are skipped. Canary queries detect thermal throttling, and labels from throttled
  periods are dropped.
- Results are written to `out/results.md` and `out/drift_results.md`.
- If DuckDB's `tpch` extension is unavailable, `scripts/03b_tpch_official_dbgen.sh` builds the
  TPC-H `dbgen` tool from source instead (untested fallback).

## Tests

```bash
bash scripts/run_tests.sh unit   # no database, under a minute
bash scripts/run_tests.sh data   # read-only checks of the generated files in out/
bash scripts/run_tests.sh db     # throwaway database rqr_test, created and dropped
bash scripts/run_tests.sh e2e    # whole pipeline on synthetic data in rqr_smoke
bash scripts/run_tests.sh all
```

Tests are numbered by pipeline component (C00 configuration … C12 end to end, C13 dashboard).
A guard stops any test tier other than `data` that points at the real database or project folder.
Tests marked `threat` probe hidden risks; see `tests/README.md`.

## Dashboard

```bash
bash scripts/dashboard.sh            # http://localhost:8765
bash scripts/dashboard.sh --no-exec  # routing only, never touches the databases
```

- **Results:** charts and tables drawn from the files in `out/`.
- **Query demo:** choose TSBS, London or TPC-H (each has its own router, trained on that dataset's
  labels), then paste a SELECT to see its 19 features, the bypass check, both
  predicted latencies, the routing decision and the features that drove it (SHAP values).
  Optionally run it on both tiers. Only single plain SELECT statements are accepted, and the
  server listens on 127.0.0.1 only.

## Datasets

| Dataset | Role | Source |
|---|---|---|
| TSBS DevOps (`cpu`): 100 hosts, 10 s interval, 30 days, 25.9M rows | training and main evaluation | generated with [TSBS](https://github.com/timescale/tsbs) |
| TPC-H SF1 | transfer test | generated with DuckDB's `tpch` extension |
| London Smart Meter (LCL): 1,000 households, 12 months, half-hourly | real telemetry, transfer test | London Datastore, CC BY 4.0 (the dataset has no query log, so its queries are generated) |

The learned baselines (a LinUCB bandit in the spirit of Bao and an MLP in the spirit of Neo) are
small re-implementations on the same 19 features, not the published systems.
