"""M5 - sensitivity of the RBF geometry to K, a and zeta.

Usage: python scripts/m5_sensitivity.py --config configs/mednist/C.yaml [key=value ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lso.experiments import run_m5  # noqa: E402
from lso.utils import parse_cli  # noqa: E402

if __name__ == "__main__":
    run_m5(parse_cli(__doc__.splitlines()[0]))
