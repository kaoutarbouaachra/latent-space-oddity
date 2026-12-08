#!/usr/bin/env bash
# Run all MedNIST configurations and aggregate the results.

set -euo pipefail

SEEDS=${1:-"0 1 2 3 4"}
read -r -a seed_list <<< "$SEEDS"

for CFG in A B C D; do
    bash scripts/run_pipeline.sh "configs/mednist/$CFG.yaml" "${seed_list[@]}"
done

python scripts/m5_sensitivity.py --config configs/mednist/A.yaml seed=0

bash scripts/run_m5_latent_dims.sh configs/mednist/A.yaml "$SEEDS"

python scripts/aggregate.py --root runs/mednist