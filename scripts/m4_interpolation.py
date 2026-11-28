"""M4 - Euclidean vs Riemannian interpolations.

Usage: python scripts/m4_interpolation.py --config configs/mednist/C.yaml [key=value ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lso.experiments import run_m4  # noqa: E402
from lso.utils import parse_cli  # noqa: E402

if __name__ == "__main__":
    run_m4(parse_cli(__doc__.splitlines()[0]))
