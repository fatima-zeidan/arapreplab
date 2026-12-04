"""``python -m arapreplab`` starts the app; ``python -m arapreplab auto data.csv`` runs the analysis without it."""
from __future__ import annotations

import sys
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    """Start the app, or run a command-line command (see :mod:`arapreplab.cli`)."""
    from .cli import main as cli_main

    return cli_main(argv)


if __name__ == "__main__":
    sys.exit(main())
