"""Step 2 - train the VAE (encoder + decoder mean, fixed decoder variance).

Usage: python scripts/train_vae.py --config configs/mednist/C.yaml [key=value ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lso.experiments import run_train_vae  # noqa: E402
from lso.utils import parse_cli  # noqa: E402

if __name__ == "__main__":
    run_train_vae(parse_cli(__doc__.splitlines()[0]))
