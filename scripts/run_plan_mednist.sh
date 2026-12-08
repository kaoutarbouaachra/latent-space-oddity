#!/usr/bin/env bash
# Run the MedNIST experiments across configurations, architectures and latent dimensions.

set -euo pipefail

SEEDS=${SEEDS:-"0 1 2 3 4"}
ROBUST_SEEDS=${ROBUST_SEEDS:-"0 1 2"}

for CFG in A C; do
    bash scripts/run_pipeline.sh "configs/mednist/$CFG.yaml" $SEEDS
done

for CFG in A_large C_large; do
    bash scripts/run_pipeline.sh "configs/mednist/$CFG.yaml" $ROBUST_SEEDS
done

python scripts/m5_sensitivity.py --config configs/mednist/A.yaml seed=0

bash scripts/run_m5_latent_dims.sh configs/mednist/A.yaml "0 1 2"

if [ "${OPTIONAL:-0}" = "1" ]; then
    for CFG in B D; do
        bash scripts/run_pipeline.sh "configs/mednist/$CFG.yaml" "0 1"
    done

    bash scripts/run_pipeline.sh configs/mednist/C_full.yaml 0
fi

python scripts/aggregate.py --root runs/mednist