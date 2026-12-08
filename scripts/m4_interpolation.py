"""Run Euclidean and Riemannian interpolation experiments (M4)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lso.experiments import run_m4
from lso.utils import parse_cli


if __name__ == "__main__":
    run_m4(parse_cli(__doc__.splitlines()[0]))