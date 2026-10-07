#!/usr/bin/env bash
# Training, baselines, leave-one-shape-out, transfer, entity holdout, drift replay. ~30-60 min.
set -euo pipefail
source ~/rqr/scripts/env.sh
python -m rqr.evaluate --seeds 5
python -m rqr.drift --seeds 3 --lam 2000 10000
echo "results in out/results.md and out/drift_results.md"
