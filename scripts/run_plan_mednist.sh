#!/usr/bin/env bash
# Recommended order of the Medical-MNIST experiments (most informative first).
#   bash scripts/run_plan_mednist.sh            # steps 1-3
#   OPTIONAL=1 bash scripts/run_plan_mednist.sh # also step 4
#
# Why this order
#   A  : the only configuration whose classes are largely separable in pixel space, i.e. where a
#        metric has room to show an effect (pixel k-means ARI ~0.8 on our splits).
#   C  : AbdomenCT and ChestCT are merged by k-means even on raw pixels: no geometry built on L2
#        image distances can separate them. Negative case.
#   *_large : a different VAE; the ranking of the metrics should not depend on it.
#   B  : contains the same hard pair as C (AbdomenCT / ChestCT), lower priority.
set -euo pipefail
SEEDS=${SEEDS:-"0 1 2 3 4"}
ROBUST_SEEDS=${ROBUST_SEEDS:-"0 1 2"}

# 1. main configurations
for CFG in A C; do
  bash scripts/run_pipeline.sh "configs/mednist/$CFG.yaml" $SEEDS
done

# 2. robustness to the VAE
for CFG in A_large C_large; do
  bash scripts/run_pipeline.sh "configs/mednist/$CFG.yaml" $ROBUST_SEEDS
done

# 3. M5 where the metric matters: K, a, zeta on A, then the latent dimension
python scripts/m5_sensitivity.py --config configs/mednist/A.yaml seed=0
bash scripts/run_m5_latent_dims.sh configs/mednist/A.yaml "0 1 2"

# 4. optional: other configurations and more training data
if [ "${OPTIONAL:-0}" = "1" ]; then
  for CFG in B D; do
    bash scripts/run_pipeline.sh "configs/mednist/$CFG.yaml" "0 1"
  done
  bash scripts/run_pipeline.sh configs/mednist/C_full.yaml 0
fi

python scripts/aggregate.py --root runs/mednist
