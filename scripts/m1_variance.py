"""Run the decoder variance evaluation (M1)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lso.experiments import run_m1
from lso.utils import parse_cli


if __name__ == "__main__":
    run_m1(parse_cli(__doc__.splitlines()[0]))