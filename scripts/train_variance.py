"""Phase 2 - fit the MLP and RBF decoder variances (VAE frozen).

Usage: python scripts/train_variance.py --config configs/mednist/C.yaml [key=value ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lso.experiments import run_train_variance  # noqa: E402
from lso.utils import parse_cli  # noqa: E402

if __name__ == "__main__":
    run_train_variance(parse_cli(__doc__.splitlines()[0]))
