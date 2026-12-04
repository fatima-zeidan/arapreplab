"""The Auto analysis window: the whole workflow with one button."""
from __future__ import annotations

import json
import time
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import TYPE_CHECKING

import customtkinter as ctk

from ..core.auto import auto_analysis
from ..core.experiment import ExperimentCancelled
from ..core.seed import set_global_seed
from ..io.reports import _json_default
from .rtl import set_textbox
from .worker import BackgroundTask
from .widgets import FONT, FONT_SMALL, MUTED, PRIMARY, SECONDARY

if TYPE_CHECKING:
    from ..core.auto import AutoReport
    from .app import AraPrepLabApp

INTRO = ("Auto analysis does the whole job in order: checks the data, runs the experiment, picks a cleaning setup "
         "with a fixed rule, tests it on texts the model has not seen, trains the final model and finds topics. "
         "Then it explains the result in plain words. It uses the settings from tab 3, and it fills in every tab, "
         "so you can look closer afterwards.")


class AutoWindow:
    def __init__(self, app: AraPrepLabApp) -> None:
        self.app = app
        self.state = app.appstate
        self.task = None
        self.report = None
        win = self.win = ctk.CTkToplevel(app)
        win.title("Auto analysis")
        win.geometry("900x640")
        win.transient(app)
        win.grid_columnconfigure(0, weight=1)
        win.grid_rowconfigure(4, weight=1)
        ctk.CTkLabel(win, text="Auto analysis", font=("Arial", 18, "bold"), anchor="w").grid(
            row=0, column=0, sticky="ew", padx=14, pady=(12, 0))
        ctk.CTkLabel(win, text=INTRO, font=FONT_SMALL, anchor="w", justify="left", wraplength=860,
                     text_color=MUTED).grid(row=1, column=0, sticky="ew", padx=14)
        s = app.experiment.read_settings()
        bar = ctk.CTkFrame(win, fg_color="transparent")
        bar.grid(row=2, column=0, sticky="ew", padx=14, pady=10)
        self.start_btn = ctk.CTkButton(bar, text="▶ Start", fg_color=PRIMARY, height=36, font=("Arial", 14, "bold"),
                                       command=self.start)
        self.start_btn.pack(side="left")
        self.cancel_btn = ctk.CTkButton(bar, text="Cancel", fg_color=SECONDARY, height=36, state="disabled",
                                        command=self.cancel)
        self.cancel_btn.pack(side="left", padx=8)
        self.settings_label = ctk.CTkLabel(
            bar, font=FONT_SMALL, anchor="w",
            text=f"Data: {Path(self.state.data_path).name}  •  {s.n_splits} folds × {s.n_repeats} repeats, "
                 f"seed {s.seed}")
        self.settings_label.pack(side="left", padx=12)
        prog = ctk.CTkFrame(win, fg_color="transparent")
        prog.grid(row=3, column=0, sticky="ew", padx=14)
        prog.grid_columnconfigure(0, weight=1)
        self.progress = ctk.CTkProgressBar(prog)
        self.progress.set(0)
        self.progress.grid(row=0, column=0, sticky="ew")
        self.status = ctk.CTkLabel(prog, text="Press Start.", font=FONT_SMALL, anchor="w")
        self.status.grid(row=1, column=0, sticky="ew")
        self.box = ctk.CTkTextbox(win, font=FONT, wrap="word")
        self.box.grid(row=4, column=0, sticky="nsew", padx=14, pady=8)
        after = ctk.CTkFrame(win, fg_color="transparent")
        after.grid(row=5, column=0, sticky="ew", padx=14, pady=(0, 12))
        self.after_btns = [
            ctk.CTkButton(after, text="Save summary (.txt)", command=self.save_text, state="disabled"),
            ctk.CTkButton(after, text="Save full report (.json)", command=self.save_json, state="disabled"),
            ctk.CTkButton(after, text="Show the results tab", command=self.to_results, state="disabled"),
        ]
        for b in self.after_btns:
            b.pack(side="left", padx=(0, 8))
        ctk.CTkButton(after, text="Close", fg_color=SECONDARY, command=self.close).pack(side="right")
        win.protocol("WM_DELETE_WINDOW", self.close)

    def start(self) -> None:
        """Run the analysis in the background on the loaded data."""
        busy = self.app.busy_with()
        if busy:
            messagebox.showinfo("Please wait", f"{busy.capitalize()} is still running. Let it finish or cancel it, "
                                               "then start Auto analysis.", parent=self.win)
            return
        settings = self.app.experiment.read_settings()
        set_global_seed(settings.seed)
        texts, labels = self.state.texts(), self.state.labels()
        self._settings = settings
        self._gen = self.state.generation
        self.start_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.t0 = time.perf_counter()
        set_textbox(self.box, "", rtl=False)
        self.settings_label.configure(text=f"Data: {Path(self.state.data_path).name}  •  {settings.n_splits} folds × "
                                           f"{settings.n_repeats} repeats, seed {settings.seed}")
        self.app.set_status("Auto analysis running…")
        self.task = BackgroundTask(self.app, lambda p, s: auto_analysis(texts, labels, settings, 5, p, s),
                                   on_done=self.finished, on_error=self.failed, on_progress=self.on_progress).start()

    def on_progress(self, done: int, total: int, message: str) -> None:
        """Move the progress bar and show the time so far."""
        self.progress.set(done / max(total, 1))
        el = time.perf_counter() - self.t0
        eta = el / max(done, 1) * (total - done) if done > 2 else 0
        left = f"  •  about {eta:.0f}s left" if eta else ""
        self.status.configure(text=f"{message}  •  {el:.0f}s so far{left}")

    def cancel(self) -> None:
        """Ask the running analysis to stop."""
        if self.task:
            self.task.cancel()
            self.status.configure(text="Cancelling…")

    def finished(self, report: AutoReport) -> None:
        """Show the summary and fill every tab with the results."""
        self.start_btn.configure(state="normal", text="▶ Start again")
        self.cancel_btn.configure(state="disabled")
        self.progress.set(1)
        if not self.state.is_current(self._gen):
            self.status.configure(text="Dropped: you opened other data while it ran. Press Start again.")
            self.app.set_status("Auto analysis finished, but you opened other data meanwhile, so its result was dropped.")
            return
        self.report = report
        self.status.configure(text=f"Finished in {report.runtime_s:.0f}s.")
        lines = []
        for line in report.summary:
            topic_line = line[:1].isdigit() and ". " in line[:4]
            lines += [f"      {line}"] if topic_line else ["", f"• {line}"]
        set_textbox(self.box, "\n".join(lines).strip("\n"))
        for b in self.after_btns:
            b.configure(state="normal")
        self._fill_tabs(report)
        self.app.set_status("Auto analysis finished. Every tab now shows its results.")

    def _fill_tabs(self, report: AutoReport) -> None:
        """Put the results into the shared state so every tab shows them."""
        st = self.state
        st.settings = self._settings
        st.config = report.config
        self.app.cleaning.show_config(report.config)
        st.emit("config")  # clears the old model display, so the new model is set after this
        st.result = report.result
        st.final_model = report.model
        st.topics = report.topics
        st.check = report.check
        st.log.add("auto", settings=self._settings.to_dict(), n_topics=5)
        self.app.experiment.show_settings(self._settings)
        self.app.export.show_model(report.model)
        if report.topics:
            self.app.topics.show(report.topics)
        st.emit("result")

    def failed(self, message: str) -> None:
        """Show what went wrong and let the user start again."""
        self.start_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        if message.startswith(ExperimentCancelled.__name__):
            self.status.configure(text="Cancelled.")
            self.app.set_status("Auto analysis cancelled.")
            return
        self.status.configure(text="Stopped.")
        first = message.split("\n")[0].split(": ", 1)[-1]
        set_textbox(self.box, f"Auto analysis could not finish:\n\n{first}", rtl=False)
        self.app.set_status("Auto analysis stopped; see its window.")

    def save_text(self) -> None:
        """Save the plain-language summary as a text file."""
        path = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="arapreplab_auto_summary.txt")
        if path:
            Path(path).write_text(self.report.text() + "\n", encoding="utf-8-sig")
            self.app.set_status(f"Summary saved: {Path(path).name}")

    def save_json(self) -> None:
        """Save the full report as JSON."""
        path = filedialog.asksaveasfilename(defaultextension=".json", initialfile="arapreplab_auto_report.json")
        if path:
            Path(path).write_text(json.dumps(self.report.to_dict(), ensure_ascii=False, indent=2,
                                             default=_json_default), encoding="utf-8")
            self.app.set_status(f"Report saved: {Path(path).name}")

    def to_results(self) -> None:
        """Bring the main window forward on the Results tab."""
        self.app.show_tab("4 Results")
        self.app.lift()

    def close(self) -> None:
        """Close the window, stopping a run first if the user agrees."""
        if self.task and self.task.running:
            if not messagebox.askyesno("Auto analysis", "Auto analysis is still running. Stop it and close?",
                                       parent=self.win):
                return
            self.task.cancel()
        self.win.destroy()
