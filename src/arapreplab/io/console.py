"""Make printed Arabic safe on Windows."""
from __future__ import annotations

import sys


def utf8_output() -> None:
    """Write printed text as UTF-8.

    On Windows, when output goes to a file or a pipe instead of a console window, Python uses the old
    Windows code page, which has no Arabic letters, and the first print of an Arabic text crashes.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
