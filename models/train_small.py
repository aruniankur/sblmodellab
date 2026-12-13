"""Single-file training using the same engine, checkpoints and CSV as full training."""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.train import main as train_main


def main(argv=None):
    return train_main(argv, single=True)


if __name__ == "__main__":
    main()
