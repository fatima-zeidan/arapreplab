"""GUI helpers. The app start-up test needs a screen, so it is skipped on Linux machines without one."""
import os

import pytest

from arapreplab.gui import rtl


def test_rtl_helpers():
    assert rtl.has_arabic("مرحبا") and not rtl.has_arabic("hello")
    assert rtl.shape("hello") == "hello"
    shaped = rtl.plot_text("مرحبا")
    assert shaped and shaped != "مرحبا"  # presentation forms, visual order
    assert rtl.widget_text("abc") == "abc"


@pytest.mark.skipif(not os.environ.get("DISPLAY") and os.name != "nt", reason="needs a display")
def test_app_starts():
    tk = pytest.importorskip("tkinter")
    try:
        from arapreplab.gui.app import AraPrepLabApp
        app = AraPrepLabApp()
    except tk.TclError:
        pytest.skip("Tk not usable here")
    app.update()
    assert app.appstate.df is None
    app.data.load_sample()
    assert app.appstate.ready
    app.destroy()
