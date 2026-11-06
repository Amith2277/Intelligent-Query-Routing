#!/usr/bin/env bash
# Resume the fresh relabel started after the DuckDB bucket fix (rqr.fix_bucket_sql), then rerun the
# analysis. Same stages as scripts/04_labels.sh minus build_pools: the existing pools, splits and
# qids are kept. Every label stage is resumable, so rerunning this continues where it stopped.
#
# The October labels were already moved to out/_archive/replaced_labels_* (copy in out/_archive/backup_pre_bucketfix);
# this script never moves or deletes labels. Run inside tmux, laptop plugged in:
#     sudo pg_ctlcluster 16 main status || sudo pg_ctlcluster 16 main start
#     bash scripts/relabel_after_bucketfix.sh 2>&1 | tee -a out/relabel_v6.log
set -euo pipefail
cd ~/rqr
source .venv/bin/activate
export RQR_ROOT=$HOME/rqr RQR_TIMESCALE=1 RQR_TIMEOUT_S=${RQR_TIMEOUT_S:-15} PYTHONPATH=$HOME/rqr/src
export RQR_PG_DSN=${RQR_PG_DSN:-"host=localhost port=5432 dbname=rqr user=postgres password=password"}
stage() { echo "=== STAGE $* $(date -u +%H:%M:%S)"; }
trap 'echo "RELABEL_FAILED at line $LINENO (exit $?)"' ERR

stage tsbs main;          python -m rqr.label --dataset tsbs   --pools main        --budget-hours 2.5
stage tpch main;          python -m rqr.label --dataset tpch   --pools main        --budget-hours 0.6
stage london main;        python -m rqr.label --dataset london --pools main        --budget-hours 0.6
stage tsbs burst,recov;   python -m rqr.label --dataset tsbs   --pools burst,recov --budget-hours 1.0
for ds in tsbs tpch london; do
  pools=main; [ "$ds" = tsbs ] && pools=main,burst,recov
  stage plan costs $ds;   python -m rqr.label --dataset $ds --pools $pools --plan-costs
done
for c in C1 C2 C3; do
  stage index $c;         python -m rqr.label --dataset tsbs --pools main,burst,recov --index $c --budget-hours 0.3
done
stage write amp;          python -m rqr.measure_write_amp
echo "LABELS_DONE"

stage evaluate;           python -m rqr.evaluate --seeds 5
stage drift;              python -m rqr.drift --seeds 3 --lam 2000 10000
echo "RELABEL_EXIT=0 $(date -u +%H:%M:%S)"
