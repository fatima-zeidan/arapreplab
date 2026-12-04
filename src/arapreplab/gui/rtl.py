"""Right-to-left helpers.

* Windows Tk shapes Arabic natively, so widget text is used as-is.
* Tk on Linux/macOS does not shape or reorder Arabic, so widget text is
  reshaped and reordered with ``arabic_reshaper`` + ``python-bidi``.
* Matplotlib 3.11 and later shape and reorder Arabic themselves (through libraqm), so plot labels are passed
  as they are. Older versions do not, so their labels are reshaped here.
"""
from __future__ import annotations

import re
import sys
from typing import TYPE_CHECKING

import arabic_reshaper
from bidi.algorithm import get_display

if TYPE_CHECKING:
    import customtkinter as ctk

_ARABIC = re.compile(r"[\u0600-\u06FF]")
# Ligatures off: the common plot fonts lack forms such as the single-glyph "Allah", which would show as a box.
_RESHAPER = arabic_reshaper.ArabicReshaper(configuration={"delete_harakat": False, "support_ligatures": False})
NATIVE_RTL = sys.platform.startswith("win")


def _matplotlib_shapes_text() -> bool:
    """True for Matplotlib 3.11 or later, which lays out Arabic on its own."""
    try:
        from matplotlib import __version__ as mpl_version
        major, minor = (int(x) for x in mpl_version.split(".")[:2])
    except (ImportError, ValueError):
        return False
    return (major, minor) >= (3, 11)


MPL_SHAPES_TEXT = _matplotlib_shapes_text()


def has_arabic(text: str) -> bool:
    """True if the text contains Arabic letters."""
    return bool(_ARABIC.search(text or ""))


def shape(text: str) -> str:
    """Reshape + reorder for renderers without Arabic support."""
    if not has_arabic(text):
        return text
    return "\n".join(get_display(_RESHAPER.reshape(line)) for line in str(text).split("\n"))


def widget_text(text: str) -> str:
    """Text for Tk widgets on this platform."""
    return text if NATIVE_RTL else shape(text)


def plot_text(text: str) -> str:
    """Text for Matplotlib labels (all platforms)."""
    return str(text) if MPL_SHAPES_TEXT else shape(str(text))


def set_textbox(box: ctk.CTkTextbox, text: str, rtl: bool = True) -> None:
    """Replace the content of a CTkTextbox, right-aligning Arabic lines."""
    box.configure(state="normal")
    box.delete("1.0", "end")
    inner = getattr(box, "_textbox", box)
    inner.tag_configure("rtl", justify="right")
    inner.tag_configure("ltr", justify="left")
    for line in str(text).split("\n"):
        tag = "rtl" if (rtl and has_arabic(line)) else "ltr"
        box.insert("end", widget_text(line) + "\n", tag)
    box.configure(state="disabled")
