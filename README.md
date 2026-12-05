# Query routing + index advisor: 12-hour run kit (WSL2, native PostgreSQL/TimescaleDB, DuckDB)

Your machine: i7-1355U (10 cores / 12 threads), 16 GB RAM, Windows + WSL2 Ubuntu-24.04.
Everything runs natively inside WSL (no Docker). Docker Desktop is not needed and its engine was
not running in your `docker info` output anyway.

## What I changed from the spec to fit 12 hours (and why)

| Item | Spec v3 | This kit | Why |
|---|---|---|---|
| TPC-H scale | SF10 | **SF1** (`SF=10 bash scripts/03_tpch.sh` if you have spare time) | SF10 cold queries and loading would eat 3+ hours of the label budget |
| Label timeout | 60 s | **15 s** (`RQR_TIMEOUT_S`) | A 60 s timeout on a slow query costs 60 s x repeats; censored labels stay valid for routing |
| Queries labeled | ~thousands per dataset | TSBS 2,500 main + 700 burst + 600 recovery, TPC-H 600, London 600 | Fits the ~6 h label cap; every stage is resumable if it hits its cap |
| Index labels | 3 candidates | same, hot tier only, ~20 min each | unchanged |
| Live validation segment | optional | **skipped** | not needed for the headline claims; add later if time allows |
| Planner / learned baselines | 6 + oracle | 6 + oracle **plus** a LinUCB bandit (Bao-style) and a neural regressor (Neo-style) | you asked to add the learned-optimizer comparison |

The learned baselines are small re-implementations on the same 19 features, not the published
systems. Say so in the report; the published systems are cited as context, never re-run.

## Step 0: Windows side (5 minutes)

1. Copy `config/wslconfig.txt` to `%UserProfile%\.wslconfig` (name must start with the dot).
   It gives WSL 11 GB RAM, 10 threads, 4 GB swap and stops WSL shutting down when idle.
   Your WSL currently sees only 7.6 GB, which is too little.
2. PowerShell: `wsl --shutdown`, then open **Ubuntu-24.04** (it is your default distro).
3. Power settings: plugged in, "Best performance" mode, sleep = never, lid open. Close Chrome and
   anything heavy before the labeling stage. Laptop CPUs throttle under a 6 hour load, so
   the harness measures canary queries and discards labels from throttled periods.

## Step 1: put the kit in the Linux filesystem and install (~25 min)

```bash
# in Ubuntu-24.04. Download rqr_kit.tar.gz to Windows first, then:
mkdir -p ~ && tar xzf /mnt/c/Users/<you>/Downloads/rqr_kit.tar.gz -C ~
cd ~/rqr
bash scripts/00_wsl_setup.sh        # PostgreSQL 16 + TimescaleDB, TSBS (Go), Python venv
source scripts/env.sh
bash scripts/smoke_test.sh          # 10-15 min on tiny synthetic data; must end with SMOKE TEST PASSED
```

Never work under `/mnt/c/...`; that path is several times slower for databases.
Run long jobs inside `tmux` (`tmux new -s rqr`), so a closed terminal does not stop them.

## Step 2: data (~1.5 h, mostly unattended)

```bash
source ~/rqr/scripts/env.sh
bash scripts/01_tsbs.sh      # FIRST: the TSBS loader recreates database 'rqr'. 25-40 min
bash scripts/02_london.sh    # downloads 759 MB, keeps a quarter of the files. 10-20 min
bash scripts/03_tpch.sh      # SF1 via DuckDB's built-in dbgen. 5-10 min
```

TPC-H "official dbgen with curl": the official kit sits behind a registration form on tpc.org, so
it cannot be fetched with curl. Two routes: (a) the default above, because DuckDB's `tpch`
extension embeds the TPC-H generator (nothing to download); (b) if `INSTALL tpch` is blocked,
`bash scripts/03b_tpch_official_dbgen.sh` fetches a GitHub mirror of the same dbgen source and
builds it (this fallback is untested).

Each prep script ends with a **parity check** (per-day row counts, entity counts, time bounds and
an integer checksum, hot vs cold). If it prints `Parity FAILED`, stop and fix before labeling.

## Step 3: pools and labels (~6 h, unattended, inside tmux)

```bash
bash scripts/04_labels.sh
```

Stages and caps: TSBS main 2.5 h, TPC-H 0.6 h, London 0.6 h, drift pools 1 h, three index
configurations 0.3 h each, plan costs and write-amplification measurement ~15 min. Re-run the same
command after an interruption: finished (query, tier, index) combinations are skipped. Watch
`tail -f out/labels_tsbs.jsonl | cut -c1-120` or the console. A line
`[canary] drift 1.45x` means thermal throttling or background load; the harness waits two
minutes, rechecks, and the loader later drops labels from bad periods.

## Step 4: analysis (~1 h)

```bash
bash scripts/05_analysis.sh
```

Writes `out/results.md` (steady state, bootstrap CIs, leave-one-shape-out, overhead, transfer to
TPC-H and London, London entity holdout) and `out/drift_results.md` (advisor decisions, recovery).

## Dashboard (results view and query demo)

```bash
bash scripts/dashboard.sh            # then open http://localhost:8765 (also from a Windows browser)
bash scripts/dashboard.sh --no-exec  # routing only, never touches the databases
```

- **Results**: charts and tables drawn from the files in `out/` (nothing is recomputed). A missing
  file hides its section.
- **Query demo** (TSBS): for a pasted SELECT, the 19 features, the eligibility checks, the
  point-lookup bypass, both predicted latencies, the decision, and the features that drove it
  (SHAP values). The router is trained like seed 0 of `rqr.evaluate` and cached in `out/_dashboard/`.
  "Run on both tiers" times the query on PostgreSQL (read-only session) and DuckDB with the
  labelling harness, 10 s cap per run. Only single plain SELECT statements are accepted, and the
  server listens on 127.0.0.1 only.

## Suggested clock (start = 0:00)

| Time | Stage |
|---|---|
| 0:00 | Windows config, `wsl --shutdown`, setup script |
| 0:30 | smoke test (go to lunch) |
| 0:50 | TSBS, London, TPC-H data |
| 2:20 | pools + labels start (tmux) |
| 8:20 | labels done |
| 8:20 to 9:30 | analysis |
| 9:30 to 11:00 | write-up from `out/*.md`; buffer for reruns |

## What to say in the report (honest wording for the abstract)

- **Overhead**: say "about 1 ms uncached, about 0.1 ms with feature caching" unless your laptop's
  `results.md` section 3 shows p99 under 1 ms. Parsing dominates.
- **London**: the data is real telemetry (5,567 households, half-hourly, CC BY 4.0) but the dataset
  contains no query log, so the recency-biased access pattern is synthetic. Write "real-world
  telemetry data with a synthetic recency-biased workload", not "authentic access patterns".
- **Baselines**: "re-implemented learned baselines (bandit router in the spirit of Bao, neural
  latency regressor in the spirit of Neo) on identical features".
- **TPC-H**: SF1 unless you ran SF10.
- **Drift**: the replay is by lookup (no concurrency). Recovery is defined in `drift.py`.

## Layout

```
rqr/
├── pyproject.toml, requirements.txt, README.md
├── src/rqr/        Python package (run modules as  python -m rqr.<module>)
├── tests/          component tests C00-C12 in tiers unit/ data/ db/ e2e/ (see tests/README.md)
├── scripts/        numbered shell pipeline, env.sh (puts src/ on PYTHONPATH), run_tests.sh
├── config/         wslconfig.txt for the Windows side
├── data/  out/     real-run data and results (RQR_ROOT=~/rqr)
└── smoke/          smoke-test sandbox, data/ and out/ (RQR_ROOT=~/rqr/smoke, wiped on every smoke run)
```

`source scripts/env.sh` is enough to run everything; alternatively `pip install -e .` in the venv.

## Files

All modules live in `src/rqr/`; tests in `tests/`.

| File | Role |
|---|---|
| `diagnose.py`, `validate_queries.py`, `validate_features.py` | regret breakdown of the router; authenticity/usefulness checks of the query workload; validation of the labels and the 19 features |
| `review_checks.py` | read-only checks from the 11 Nov review: variant chosen per split, per-query accuracy vs total latency, drift with bootstrap intervals, router vs classifier with equal training data |
| `features.py` | 19-feature sqlglot extractor, canonical templates |
| `querygen.py`, `querygen_other.py` | TSBS (8 shapes), London (8), TPC-H (5) generators, dual-dialect SQL |
| `harness.py`, `label.py` | measurement harness (timeouts, repeats, canaries, fingerprints, resume) and CLI |
| `prep_*.py`, `synth_data.py` | dataset loading, Parquet export, parity, hot-tier trim; synthetic smoke data |
| `build_pools.py`, `splits.py`, `data.py` | pools, features, splits, label joins |
| `models.py`, `evaluate.py` | regressors, baselines, metrics, all routing experiments |
| `candidates.py`, `drift.py`, `scheduler.py`, `measure_write_amp.py` | indexes, advisor, drift replay, write amplification |
| `robustness.py`, `rule_baseline.py`, `cold_delay.py`, `cold_calibrate.py`, `compression_baseline.py`, `bucket_test.py` | re-drawn splits, transfer uncertainty, out-of-range queries; model-free point-lookup rules vs the router; cold tier on simulated object storage, and that delay model checked against real reads over HTTP (DuckDB httpfs, delayed local server; `cold_delay --calibrated` re-scores with the measured correction); TimescaleDB compression baseline; DuckDB bucketing timing |
| `tests/` | component test suite, run with `bash scripts/run_tests.sh {unit,data,db,e2e,all}`; see `tests/README.md` |
