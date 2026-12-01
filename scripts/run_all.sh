#!/usr/bin/env bash
# All configurations of one dataset, several seeds, then M5 on configuration A and aggregation.
# For Medical-MNIST, scripts/run_plan_mednist.sh runs the experiments in the recommended order.
#   bash scripts/run_all.sh mednist "0 1 2 3 4"
#   bash scripts/run_all.sh cifar10 "0 1 2"
set -euo pipefail
DATASET=${1:-mednist}
SEEDS=${2:-"0 1 2 3 4"}
for CFG in A B C D; do
  bash scripts/run_pipeline.sh "configs/$DATASET/$CFG.yaml" $SEEDS
done
python scripts/m5_sensitivity.py --config "configs/$DATASET/A.yaml" seed=0
bash scripts/run_m5_latent_dims.sh "configs/$DATASET/A.yaml" "$SEEDS"
python scripts/aggregate.py --root "runs/$DATASET"
