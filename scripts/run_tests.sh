#!/usr/bin/env bash
# Run the test suite one tier at a time (each tier is its own pytest process: rqr.common reads its
# environment at import). Reports go to out/test_reports/<timestamp>_<tier>.txt.
#
#   bash scripts/run_tests.sh unit        # < 1 min, no database
#   bash scripts/run_tests.sh data        # ~1 min, read-only checks of the real out/ artifacts
#   bash scripts/run_tests.sh db          # ~5 min, throwaway database rqr_test (created and dropped)
#   bash scripts/run_tests.sh e2e         # 10-15 min, smoke pipeline on rqr_smoke, then end-to-end tests
#   bash scripts/run_tests.sh all         # unit, data, db, e2e in that order
#   bash scripts/run_tests.sh unit -k features   # extra arguments go to pytest
#
# Exit code: 0 only if every requested tier passed.
set -uo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
[ -f .venv/bin/activate ] && source .venv/bin/activate
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
REPORTS="$HERE/out/test_reports"
mkdir -p "$REPORTS"
STAMP="$(date +%Y-%m-%d_%H%M%S)"

tier="${1:-unit}"; shift || true
case "$tier" in
  all) tiers=(unit data db e2e) ;;
  unit|data|db|e2e) tiers=("$tier") ;;
  *) echo "usage: $0 {unit|data|db|e2e|all} [pytest args]"; exit 2 ;;
esac

status=0
for t in "${tiers[@]}"; do
  report="$REPORTS/${STAMP}_${t}.txt"
  echo "=== tier: $t  (report: $report)"
  if [ "$t" = "e2e" ]; then
    # the smoke script builds the synthetic pipeline on rqr_smoke / ~/rqr/smoke, then runs tests/e2e
    RQR_SKIP_ENV=1 bash "$HERE/scripts/smoke_test.sh" "$@" 2>&1 | tee "$report"
    rc=${PIPESTATUS[0]}
  else
    ( unset RQR_ROOT RQR_PG_DSN; RQR_TEST_TIER="$t" python -m pytest "tests/$t" -ra "$@" ) 2>&1 | tee "$report"
    rc=${PIPESTATUS[0]}
  fi
  echo "=== tier $t exit code $rc" | tee -a "$report"
  [ "$rc" -ne 0 ] && status=1
done
exit $status
