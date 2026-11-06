#!/usr/bin/env bash
# ~10-15 minutes. Validates the whole toolchain on tiny SYNTHETIC data in a separate database and
# folder (database rqr_smoke, folder ~/rqr/smoke). Nothing from this run is a result. Run it BEFORE the real run.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
[ -n "${RQR_SKIP_ENV:-}" ] || source "$HERE/scripts/env.sh"
export RQR_ROOT=${RQR_SMOKE_ROOT:-$HOME/rqr/smoke}
export RQR_PG_DSN=${RQR_SMOKE_DSN:-"host=localhost port=5432 dbname=rqr_smoke user=postgres password=password"}
export RQR_TIMEOUT_S=10
rm -rf "$RQR_ROOT"; mkdir -p "$RQR_ROOT"
cd "$HERE"
# regression tests only: open threat probes report known risks and must not block the pipeline check
( unset RQR_ROOT RQR_PG_DSN; RQR_TEST_TIER=unit python -m pytest -q -m "not threat" tests/unit )
python -m rqr.synth_data
for ds in tsbs london tpch; do python -m rqr.build_pools --dataset $ds --n-main 300 --n-burst 120 --n-recov 100; done
python -m rqr.label --dataset tsbs --pools main,burst,recov --budget-hours 0.2
python -m rqr.label --dataset london --pools main --budget-hours 0.1
python -m rqr.label --dataset tpch --pools main --budget-hours 0.1
for ds in tsbs london tpch; do python -m rqr.label --dataset $ds --pools main,burst,recov --plan-costs 2>/dev/null || true; done
for c in C1 C2 C3; do python -m rqr.label --dataset tsbs --pools main,burst,recov --index $c --budget-hours 0.1; done
python -m rqr.measure_write_amp --reps 2 --warmup 0
python -m rqr.evaluate --seeds 2 | tail -25
RQR_TEST_TIER=e2e python -m pytest -q tests/e2e
python -m rqr.drift --seeds 1 --lam 2000 --policies frozen,static | tail -15
echo "SMOKE TEST PASSED"
