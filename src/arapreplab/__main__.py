"""``python -m arapreplab`` starts the GUI."""
from __future__ import annotations


def main() -> None:
    """Start the GUI."""
    from .gui.app import run

    run()


if __name__ == "__main__":
    main()
