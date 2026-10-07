#!/usr/bin/env bash
# TPC-H via DuckDB's built-in dbgen (the TPC-H generator code is embedded in the tpch extension,
# so there is nothing to download or register). SF=1 for the 12-hour plan; SF=10 if you have time.
set -euo pipefail
source ~/rqr/scripts/env.sh
SF=${SF:-1}
python -m rqr.prep_tpch --sf "$SF"
