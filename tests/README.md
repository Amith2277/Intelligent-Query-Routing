# Test suite

Component-by-component tests for the `rqr` pipeline. Every component has a number (C00–C12) in
pipeline order. Each test file name starts with the number of the component it tests, so the
suite reads (and runs) in the same order the data flows. A component's tests may assume that the
components before it work.

## Run

```bash
bash scripts/run_tests.sh unit     # < 1 min, no database (also what plain `pytest` runs)
bash scripts/run_tests.sh data     # ~1 min, read-only checks of the real artifacts in out/
bash scripts/run_tests.sh db       # ~1 min, creates and drops the throwaway database rqr_test
bash scripts/run_tests.sh e2e      # 10-15 min, smoke pipeline on rqr_smoke, then tests/e2e
bash scripts/run_tests.sh all      # all four, in that order
bash scripts/run_tests.sh unit -k harness      # extra arguments go to pytest
```

Reports are written to `out/test_reports/<timestamp>_<tier>.txt`. The summary line at the end of
each run separates the two kinds of failure:

- **regression failure:** something that used to work is broken. Fix it.
- **threat probe** (tests marked `@pytest.mark.threat`): a test that probes a hidden or future
  risk. A failure means the risk is real today. Each probe's docstring says what goes wrong and
  why it matters. When the risk is fixed, the probe passes and stays as a regression test.

## Tiers and safety

| Tier | Folder | Needs | Isolation |
|---|---|---|---|
| unit | `tests/unit` | nothing | temp `RQR_ROOT`; the DB address is deliberately unreachable |
| data | `tests/data` | the real `out/` | read-only; the DB address is unreachable |
| db | `tests/db` | PostgreSQL + TimescaleDB, DuckDB | throwaway `rqr_test` (dropped afterwards; keep it with `RQR_KEEP_TEST_DB=1`) + temp `RQR_ROOT` |
| e2e | `tests/e2e` | PostgreSQL | smoke database `rqr_smoke` + `~/rqr/smoke` |

`tests/conftest.py` sets the environment before any `rqr` module is imported, because
`rqr.common` reads `RQR_ROOT` and `RQR_PG_DSN` at import. It **aborts the session** if a tier other
than `data` points at the production folder `~/rqr` or the production database `rqr`. Each tier runs
as its own pytest process, which `scripts/run_tests.sh` handles.

## Components

| # | Component | Modules | Unit | Data | DB | E2E |
|---|---|---|---|---|---|---|
| C00 | Environment & config | `common`, `requirements.txt` | `test_c00_config` | | | |
| C01 | Data prep & tier parity | `prep_common`, `prep_*`, `synth_data` | `test_c01_prep_helpers` | | `test_c01_prep_parity` | |
| C02 | Dataset context | `common` (context) | (in `test_c00_config`) | | `test_c02_context` | |
| C03 | Query generation & scheduler | `querygen`, `querygen_other`, `scheduler` | `test_c03_querygen` | | `test_c03_dialect_equivalence` | |
| C04 | Feature extraction | `features` | `test_c04_features` | | | |
| C05 | Pools & splits | `build_pools`, `splits` | `test_c05_pools_splits` | `test_c05_pool_artifacts` | | |
| C06 | Measurement harness | `harness`, `label` | `test_c06_harness` | | `test_c06_harness_live` | |
| C07 | Label loading | `data` | `test_c07_labels` | `test_c07_label_artifacts` | | |
| C08 | Models & baselines | `models` | `test_c08_models` | | | |
| C09 | Evaluation & robustness | `evaluate`, `robustness`, `rule_baseline`, `validate_features`, `compression_baseline` (analysis) | `test_c09_evaluation` | `test_c09_result_artifacts` | | |
| C10 | Drift replay & index advisor | `drift`, `candidates` | `test_c10_drift_advisor` | (in `test_c09_result_artifacts`) | | |
| C11 | Cost tools & alternate baselines | `measure_write_amp`, `compression_baseline`, `bucket_test`, `fix_bucket_sql`, `cold_delay`, `cold_calibrate` | `test_c11_cost_tools` | | `test_c11_db_cleanup` | |
| C12 | End to end | whole pipeline | | | | `test_c12_synthetic_pipeline` |
| C13 | Dashboard (results view, query demo) | `dashboard`, `dashboard_static/index.html` | `test_c13_dashboard` | `test_c13_dashboard_results`, `test_c13_dashboard_datasets` | | |

## Golden files

`tests/golden/*.json` hold fixed outputs of the query generators (`querygen.json`) and the feature
extractor (`features.json`). If one changes, generated pools and stored features no longer match
the code, typically after a library upgrade. Rewrite them only for an intended, reviewed change:

```bash
RQR_UPDATE_GOLDEN=1 bash scripts/run_tests.sh unit -k golden
```

## Adding a test

1. Find the component in the table above. A new module gets the next free number, or joins the
   component it belongs to.
2. Pick the tier by what the test needs: nothing → `unit`; the real `out/` files → `data`; a live
   database → `db`; the whole pipeline → `e2e`.
3. Add it to `tests/<tier>/test_cNN_<component>.py`, and give the file a docstring listing the
   threats it covers.
4. Mark tests that probe a risk, rather than check existing behaviour, with `@pytest.mark.threat`.
5. Shared fixtures (`tsbs_ctx`, `synth_frame`, `golden`) are in `tests/conftest.py`. The db-tier
   fixtures (`ctx`, `pg`, `cold`, `n_hosts`) are in `tests/db/conftest.py`.
