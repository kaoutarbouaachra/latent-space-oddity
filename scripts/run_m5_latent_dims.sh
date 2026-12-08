#!/usr/bin/env bash
# Evaluate the effect of latent dimension on variance estimation and clustering.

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