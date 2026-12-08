"""Print the run directory of a configuration."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lso.utils import parse_cli, run_dir  # noqa: E402

if __name__ == "__main__":
    print(run_dir(parse_cli("Print the run directory")))
