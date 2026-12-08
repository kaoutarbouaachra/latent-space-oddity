#!/usr/bin/env bash
# Run the MedNIST experimental pipeline for a given configuration and seeds.

set -euo pipefail

CONFIG=$1
shift || true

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