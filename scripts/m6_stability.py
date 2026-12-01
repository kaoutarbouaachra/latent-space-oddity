"""M6 - stability of the latent geometries under retraining (protocol of Syrota et al., 2024).

Usage:
  python scripts/m6_stability.py --configs configs/mednist/A.yaml configs/mednist/A_ens.yaml [--out DIR]
         [--n-boot 2000] [--set key=value ...]

Reads results/m2_pair_distances.npz of every seed found for each configuration (run M2 first, for
several seeds). Configurations must share their splits (same classes, sizes and split_seed).
``--set`` overrides are applied to every configuration (e.g. --set model.latent_dim=5).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lso.experiments import run_m6  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs", nargs="+", required=True, help="YAML configs (all seeds of each are read)")
    parser.add_argument("--out", default=None, help="output directory (default: <first config>/stability_d<d>)")
    parser.add_argument("--n-boot", type=int, default=2000, help="seed bootstrap replicates")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides", help="dot-list overrides, e.g. seed=0")
    args = parser.parse_args()
    run_m6(args.configs, args.overrides, args.out, n_boot=args.n_boot)
