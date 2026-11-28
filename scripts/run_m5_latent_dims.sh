#!/usr/bin/env bash
# M5 - effect of the latent dimension: retrain the VAE with d = 5 and d = 10 (d = 2 is the main run).
# For d > 2 the geodesic graph is a k-NN graph and clustering falls back to k-medoids for every
# metric (reported as an adaptation of the protocol); the 2-D maps / figures are skipped.
#   bash scripts/run_m5_latent_dims.sh configs/mednist/C.yaml "0 1 2"
set -euo pipefail
CONFIG=$1
SEEDS=${2:-0}
for DIM in 5 10; do
  for SEED in $SEEDS; do
    OVR="model.latent_dim=$DIM clustering.algorithm=kmedoids"
    python scripts/train_vae.py        --config "$CONFIG" seed=$SEED $OVR
    python scripts/train_variance.py   --config "$CONFIG" seed=$SEED $OVR
    python scripts/m1_variance.py      --config "$CONFIG" seed=$SEED $OVR
    python scripts/m2_m3_clustering.py --config "$CONFIG" seed=$SEED $OVR
  done
done
