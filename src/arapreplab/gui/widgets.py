"""Small reusable widgets: embedded Matplotlib figure, section headers."""
from __future__ import annotations

from typing import TypeVar

import customtkinter as ctk
from matplotlib.axes import Axes
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

W = TypeVar("W")

FONT = ("Arial", 14)
FONT_SMALL = ("Arial", 12)
FONT_TITLE = ("Arial", 17, "bold")
MUTED = ("gray40", "gray65")  # help text: dark grey in light mode, light grey in dark mode


class PlotFrame(ctk.CTkFrame):
    """A frame holding one Matplotlib figure drawn with FigureCanvasTkAgg."""

    def __init__(self, master: ctk.CTkBaseClass, width: float = 6.5, height: float = 3.6, **kw: object) -> None:
        super().__init__(master, **kw)
        self.figure = Figure(figsize=(width, height), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        # redo the layout whenever the window changes size, so labels are never cut off
        self.canvas.get_tk_widget().bind("<Configure>", self._resized, add="+")

    def _resized(self, _event: object = None) -> None:
        if self.figure.axes:
            try:
                self.figure.tight_layout()
            except ValueError:
                pass
            self.canvas.draw_idle()

    def placeholder(self, text: str) -> None:
        """Grey text in an empty chart, saying what will appear there."""
        ax = self.new_axes()
        ax.text(0.5, 0.5, text, ha="center", va="center", color="gray", fontsize=12, transform=ax.transAxes)
        ax.set_axis_off()
        self.draw()

    def new_axes(self) -> Axes:
        """Clear the figure and return a fresh axes."""
        self.figure.clear()
        return self.figure.add_subplot(111)

    def draw(self) -> None:
        """Lay out and redraw the figure."""
        self.figure.tight_layout()
        self.canvas.draw_idle()


def header(master: ctk.CTkBaseClass, text: str) -> ctk.CTkLabel:
    """A bold section title."""
    return ctk.CTkLabel(master, text=text, font=FONT_TITLE, anchor="w")


def hint(master: ctk.CTkBaseClass, text: str) -> ctk.CTkLabel:
    """A grey line of help text."""
    return ctk.CTkLabel(master, text=text, font=FONT_SMALL, anchor="w", justify="left", text_color=MUTED,
                        wraplength=900)


class Tooltip:
    """A small yellow note that appears when the mouse rests on a widget."""

    def __init__(self, widget: ctk.CTkBaseClass, text: str, delay_ms: int = 450) -> None:
        self.widget, self.text, self.delay_ms = widget, text, delay_ms
        self._after = None
        self._tip = None
        try:
            widget.bind("<Enter>", self._schedule, add="+")
            widget.bind("<Leave>", self._hide, add="+")
            widget.bind("<ButtonPress>", self._hide, add="+")
        except NotImplementedError:
            # CTkSegmentedButton does not take bindings itself, but its inner buttons do
            for child in widget.winfo_children():
                Tooltip(child, text, delay_ms)

    def _schedule(self, _event: object = None) -> None:
        self._cancel()
        self._after = self.widget.after(self.delay_ms, self._show)

    def _cancel(self) -> None:
        if self._after:
            self.widget.after_cancel(self._after)
            self._after = None

    def _show(self) -> None:
        import tkinter as tk
        if self._tip or not self.widget.winfo_exists():
            return
        x = self.widget.winfo_rootx() + 16
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self._tip = tk.Toplevel(self.widget)
        self._tip.wm_overrideredirect(True)
        self._tip.wm_geometry(f"+{x}+{y}")
        tk.Label(self._tip, text=self.text, justify="left", background="#FFF8DC", foreground="#222222",
                 relief="solid", borderwidth=1, wraplength=380, font=FONT_SMALL, padx=8, pady=5).pack()

    def _hide(self, _event: object = None) -> None:
        self._cancel()
        if self._tip:
            self._tip.destroy()
            self._tip = None


def tip(widget: W, text: str) -> W:
    """Attach a tooltip and return the widget, so it can be used inline."""
    Tooltip(widget, text)
    return widget


def card(master: ctk.CTkBaseClass, title: str = "") -> ctk.CTkFrame:
    """A rounded panel with an optional bold title, used to group related controls."""
    frame = ctk.CTkFrame(master, corner_radius=10)
    if title:
        ctk.CTkLabel(frame, text=title, font=("Arial", 14, "bold"), anchor="w").pack(anchor="w", padx=12,
                                                                                    pady=(8, 2))
    return frame


PRIMARY = ("#2B6CB0", "#3B82C4")
SECONDARY = ("#5B6B7C", "#4A5868")
GOOD, BAD, NEUTRAL = "#2F855A", "#C53030", "gray45"
