"""M1 - variance estimation: maps, NLL, calibration, OOD.

Usage: python scripts/m1_variance.py --config configs/mednist/C.yaml [key=value ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lso.experiments import run_m1  # noqa: E402
from lso.utils import parse_cli  # noqa: E402

if __name__ == "__main__":
    run_m1(parse_cli(__doc__.splitlines()[0]))
