#!/usr/bin/env bash
# Pools + labels. Hard time caps per stage (hours); every stage is resumable: if it stops at its
# cap, rerun the same command later and it continues. Do not use the laptop for anything else
# while this runs (plugged in, "Best performance" power mode, lid open, no browser).
set -euo pipefail
source ~/rqr/scripts/env.sh
python -m rqr.build_pools --dataset tsbs   --n-main 2500 --n-burst 700 --n-recov 600
python -m rqr.build_pools --dataset tpch   --n-main 600
python -m rqr.build_pools --dataset london --n-main 600

python -m rqr.label --dataset tsbs   --pools main        --budget-hours 2.5
python -m rqr.label --dataset tpch   --pools main        --budget-hours 0.6
python -m rqr.label --dataset london --pools main        --budget-hours 0.6
python -m rqr.label --dataset tsbs   --pools burst,recov --budget-hours 1.0
for ds in tsbs tpch london; do
  pools=main; [ "$ds" = tsbs ] && pools=main,burst,recov
  python -m rqr.label --dataset $ds --pools $pools --plan-costs
done
for c in C1 C2 C3; do
  python -m rqr.label --dataset tsbs --pools main,burst,recov --index $c --budget-hours 0.3
done
python -m rqr.measure_write_amp
echo "labels done"
