#!/usr/bin/env bash
# Start the local dashboard (results view + query demo) on http://127.0.0.1:8765.
#
#   bash scripts/dashboard.sh                # results view, query demo, and running queries on both tiers
#   bash scripts/dashboard.sh --no-exec      # never touch the databases (routing only)
#   bash scripts/dashboard.sh --port 9000
#
# From Windows, open http://localhost:8765 in a browser while this runs (WSL forwards localhost).
# Running queries needs PostgreSQL up: `sudo service postgresql start` if it is not.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
[ -f .venv/bin/activate ] && source .venv/bin/activate
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
exec python -m rqr.dashboard "$@"
