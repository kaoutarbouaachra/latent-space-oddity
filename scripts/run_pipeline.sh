#!/usr/bin/env bash
# Full protocol for one configuration and one or more seeds.
#   bash scripts/run_pipeline.sh configs/mednist/C.yaml            # seed 0
#   bash scripts/run_pipeline.sh configs/mednist/C.yaml 0 1 2 3 4  # 5 independent VAEs
# Extra overrides can be passed with the OVERRIDES env variable, e.g.
#   OVERRIDES="model.latent_dim=5" bash scripts/run_pipeline.sh configs/mednist/C.yaml 0
set -euo pipefail
CONFIG=$1; shift || true
SEEDS=${@:-0}
OVR=${OVERRIDES:-}
for SEED in $SEEDS; do
  echo "=== $CONFIG | seed $SEED ==="
  python scripts/prepare_data.py     --config "$CONFIG" seed=$SEED $OVR
  python scripts/train_vae.py        --config "$CONFIG" seed=$SEED $OVR
  python scripts/train_variance.py   --config "$CONFIG" seed=$SEED $OVR
  python scripts/m1_variance.py      --config "$CONFIG" seed=$SEED $OVR
  python scripts/m2_m3_clustering.py --config "$CONFIG" seed=$SEED $OVR
  python scripts/m4_interpolation.py --config "$CONFIG" seed=$SEED $OVR
done
