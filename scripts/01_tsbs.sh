#!/usr/bin/env bash
# TSBS cpu-only, 100 hosts, 10 s interval, 30 days (~25.9M rows). ~25-40 min on the laptop.
# NOTE: the TSBS loader DROPS AND RECREATES the database 'rqr'. Run this step FIRST; rerunning it
# later wipes the TPC-H and London hot tables (rerun steps 2 and 3 afterwards).
set -euo pipefail
source ~/rqr/scripts/env.sh
mkdir -p data
if [ ! -s data/tsbs_cpu.gz ]; then
  echo "generating TSBS data..."
  tsbs_generate_data --use-case=cpu-only --seed=42 --scale=100 \
    --timestamp-start=2026-08-02T00:00:00Z --timestamp-end=2026-09-01T00:00:00Z \
    --log-interval=10s --format=timescaledb | gzip > data/tsbs_cpu.gz
fi
ls -lh data/tsbs_cpu.gz
echo "loading into TimescaleDB (hostname kept on the cpu table)..."
zcat data/tsbs_cpu.gz | tsbs_load_timescaledb \
  --postgres="sslmode=disable" --host=localhost --port=5432 --user=postgres --pass=password \
  --admin-db-name=postgres --db-name=rqr --workers=4 --batch-size=10000 \
  --use-hypertable=true --chunk-time=12h --in-table-partition-tag=true
psql "$RQR_PG_DSN" -c '\d cpu' | head -20
echo "exporting to Parquet, checking parity, trimming the hot tier to 7 days..."
python -m rqr.prep_tsbs
psql "$RQR_PG_DSN" -c '\di' | head -20      # TSBS baseline indexes (the advisor only adds to these)
