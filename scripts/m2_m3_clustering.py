"""M2/M3 - Euclidean vs Riemannian clustering and metric ablation.

Usage: python scripts/m2_m3_clustering.py --config configs/mednist/C.yaml [key=value ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lso.experiments import run_m2_m3  # noqa: E402
from lso.utils import parse_cli  # noqa: E402

if __name__ == "__main__":
    run_m2_m3(parse_cli(__doc__.splitlines()[0]))
