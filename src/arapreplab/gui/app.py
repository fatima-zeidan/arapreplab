"""Main window."""
from __future__ import annotations

from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

from .. import __version__
from ..core.pipeline import PreprocessConfig
from ..io.session import Session, load_session, save_session
from . import help_text
from .auto_window import AutoWindow
from .state import AppState
from .tabs.cleaning_tab import CleaningTab
from .tabs.data_tab import DataTab
from .tabs.experiment_tab import ExperimentTab
from .tabs.export_tab import ExportTab
from .tabs.results_tab import ResultsTab
from .tabs.topics_tab import TopicsTab
from .tabs.transformer_tab import TransformerTab
from .widgets import FONT_SMALL, GOOD, PRIMARY, SECONDARY, tip

TABS = ["1 Data", "2 Cleaning", "3 Experiment", "4 Results", "5 Topics", "6 Predict & Export", "7 BERT check"]
SHORT = ["Data", "Cleaning", "Experiment", "Results", "Topics", "Predict", "BERT"]
SCALES = {"Small": 0.9, "Normal": 1.0, "Large": 1.15, "Larger": 1.3}


class AraPrepLabApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"AraPrepLab {__version__} - Arabic text preprocessing workbench")
        self.geometry("1280x840")
        self.minsize(1050, 700)
        self.appstate = AppState()

        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=12, pady=(8, 0))
        top.grid_columnconfigure(1, weight=1)  # the subtitle takes the spare room, and is hidden when there is none
        ctk.CTkLabel(top, text="AraPrepLab", font=("Arial", 22, "bold")).grid(row=0, column=0, padx=(0, 10))
        self.subtitle = ctk.CTkLabel(top, text="Which Arabic cleaning steps help on your data?", font=("Arial", 14),
                                     anchor="w")
        self.subtitle.grid(row=0, column=1, sticky="w")
        ctk.CTkButton(top, text="How it works", width=100, fg_color=SECONDARY, command=self.how_it_works).grid(
            row=0, column=2, padx=(10, 6))
        tip(ctk.CTkButton(top, text="⚡ Auto analysis", width=130, fg_color=GOOD, hover_color="#276749",
                          font=("Arial", 13, "bold"), command=self.auto_analysis),
            "Runs everything in order with one click and explains the result in plain words. Load your data in "
            "tab 1 first.").grid(row=0, column=3, padx=(0, 16))
        ctk.CTkLabel(top, text="Seed:").grid(row=0, column=4)
        self.seed_var = ctk.StringVar(value=str(self.appstate.seed))
        tip(ctk.CTkEntry(top, textvariable=self.seed_var, width=64), help_text.SEED_TIP).grid(row=0, column=5,
                                                                                            padx=(4, 12))
        ctk.CTkButton(top, text="Open session", width=104, command=self.open_session).grid(row=0, column=6, padx=2)
        ctk.CTkButton(top, text="Save session", width=104, command=self.save_session).grid(row=0, column=7,
                                                                                         padx=(2, 12))
        self.scale_var = ctk.StringVar(value="Normal")
        tip(ctk.CTkOptionMenu(top, values=list(SCALES), variable=self.scale_var, width=92, command=self._scale),
            help_text.SCALE_TIP).grid(row=0, column=8, padx=(0, 8))
        self.theme = ctk.CTkSegmentedButton(top, values=["Light", "Dark"], command=self._theme)
        self.theme.set("Light")
        self.theme.grid(row=0, column=9)
        top.bind("<Configure>", self._fit_top)
        self.top = top

        # the guide bar is packed before the tabs so it always keeps its place at the bottom
        guide = ctk.CTkFrame(self, corner_radius=0, height=46)
        guide.pack(side="bottom", fill="x")
        self.steps_label = ctk.CTkLabel(guide, text="", font=FONT_SMALL, anchor="w")
        self.steps_label.pack(side="left", padx=12, pady=8)
        self.next_btn = ctk.CTkButton(guide, text="Next →", width=150, fg_color=PRIMARY, command=self.next_tab)
        self.next_btn.pack(side="right", padx=(4, 12), pady=8)
        self.back_btn = ctk.CTkButton(guide, text="← Back", width=90, fg_color=SECONDARY, command=self.back_tab)
        self.back_btn.pack(side="right", padx=4, pady=8)
        self.guide_label = ctk.CTkLabel(guide, text="", font=("Arial", 13), anchor="e", justify="right",
                                        text_color=GOOD, wraplength=430)
        self.guide_label.pack(side="right", padx=12)
        self.status_text = ""

        self.tabs = ctk.CTkTabview(self, command=self._tab_changed)
        self.tabs.pack(fill="both", expand=True, padx=12, pady=(8, 6))
        frames = {name: self.tabs.add(name) for name in TABS}
        self.data = DataTab(frames[TABS[0]], self)
        self.cleaning = CleaningTab(frames[TABS[1]], self)
        self.experiment = ExperimentTab(frames[TABS[2]], self)
        self.results = ResultsTab(frames[TABS[3]], self)
        self.topics = TopicsTab(frames[TABS[4]], self)
        self.export = ExportTab(frames[TABS[5]], self)
        self.bert = TransformerTab(frames[TABS[6]], self)
        for event in ("data", "config", "result"):
            self.appstate.subscribe(event, self.refresh_guide)
        self.refresh_guide()

    # guide bar ------------------------------------------------------------------
    def done_steps(self) -> list:
        """Which of the seven steps have been done, in tab order."""
        st = self.appstate
        return [st.ready, st.ready and st.config != PreprocessConfig(), st.result is not None,
                st.result is not None and st.config == st.result.best.config, st.topics is not None,
                st.final_model is not None, st.transformer is not None]

    def advice(self) -> str:
        """One line on what to do next, for the tab that is open."""
        st = self.appstate
        tab = self.tabs.get()
        if not st.ready:
            return "Start by opening a file, or press Load sample data."
        return {
            TABS[0]: "Check the audit for warnings, then pick cleaning steps.",
            TABS[1]: "Tick steps, press Preview, then Use this configuration. Or go straight to the experiment.",
            TABS[2]: "Press Run experiment. You can keep using the app while it runs.",
            TABS[3]: ("Run the experiment first." if st.result is None else
                      "The answer is in the summary at the top. Then press Use best configuration to keep the best setup."),
            TABS[4]: "Pick a number of topics and press Find topics.",
            TABS[5]: ("Press Train final model first." if st.final_model is None else
                      "Try new sentences, check the mistakes, and save your session as a script."),
            TABS[6]: "Optional: see whether a BERT model beats your best setup.",
        }.get(tab, "")

    def refresh_guide(self, *_args: object) -> None:
        """Redraw the bottom bar: done steps, advice, and the Back/Next buttons."""
        marks = "   ".join(f"{'✓' if ok else '○'} {name}" for ok, name in zip(self.done_steps(), SHORT))
        self.steps_label.configure(text=marks)
        self.guide_label.configure(text=self.status_text or self.advice())
        i = TABS.index(self.tabs.get())
        self.back_btn.configure(state="normal" if i > 0 else "disabled")
        if i < len(TABS) - 1:
            self.next_btn.configure(state="normal", text=f"Next: {SHORT[i + 1]} →")
        else:
            self.next_btn.configure(state="disabled", text="Last step")
        self.status_text = ""

    def _tab_changed(self) -> None:
        """A new tab gets its own advice, not the last message from another tab."""
        self.status_text = ""
        self.refresh_guide()

    def set_status(self, text: str) -> None:
        """Show a short message in the guide bar until the next tab change."""
        self.status_text = text
        self.refresh_guide()
        self.status_text = text

    def next_tab(self) -> None:
        """Go to the next tab."""
        i = TABS.index(self.tabs.get())
        if i < len(TABS) - 1:
            self.show_tab(TABS[i + 1])

    def back_tab(self) -> None:
        """Go to the previous tab."""
        i = TABS.index(self.tabs.get())
        if i > 0:
            self.show_tab(TABS[i - 1])

    def busy_with(self) -> str:
        """Name of the long job that is running (experiment or Auto analysis), or an empty string."""
        if self.experiment.task is not None and self.experiment.task.running:
            return "the experiment in tab 3"
        win = getattr(self, "auto_window", None)
        if win is not None and win.task is not None and win.task.running:
            return "Auto analysis"
        return ""

    def auto_analysis(self) -> None:
        """Open the Auto analysis window (data must be loaded first)."""
        if not self.appstate.ready:
            messagebox.showinfo("No data", "Load your data and choose the columns in tab 1 first, then press Auto "
                                           "analysis.")
            return
        win = getattr(self, "auto_window", None)
        if win is not None and win.win.winfo_exists():
            win.win.lift()
            return
        self.auto_window = AutoWindow(self)

    def how_it_works(self) -> None:
        """A small window with the workflow in seven steps."""
        win = ctk.CTkToplevel(self)
        win.title("How AraPrepLab works")
        win.geometry("700x560")
        win.transient(self)
        box = ctk.CTkTextbox(win, font=("Arial", 14), wrap="word")
        box.pack(fill="both", expand=True, padx=12, pady=12)
        box.insert("1.0", help_text.HOW_IT_WORKS)
        box.configure(state="disabled")
        ctk.CTkButton(win, text="Close", command=win.destroy).pack(pady=(0, 12))

    # settings -------------------------------------------------------------------
    def get_seed(self) -> int:
        """Read the seed box; fall back to 42 if it is not a whole number."""
        try:
            seed = int(self.seed_var.get().strip())
            if not 0 <= seed < 2 ** 32:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Seed", "The seed must be a whole number from 0 to 4,294,967,295, so 42 is used "
                                           "instead.")
            seed = 42
            self.seed_var.set("42")
        self.appstate.seed = seed
        return seed

    def save_session(self) -> None:
        """Write data file, columns, cleaning, experiment settings and seed to a JSON file."""
        st = self.appstate
        path = filedialog.asksaveasfilename(defaultextension=".json", initialfile="arapreplab_session.json",
                                            filetypes=[("Session", "*.json")])
        if not path:
            return
        session = Session(st.data_path, st.text_column, st.label_column, st.config,
                          self.experiment.read_settings(), self.get_seed(), st.drop_duplicates)
        save_session(session, path)
        self.set_status(f"Session saved: {Path(path).name}")

    def open_session(self) -> None:
        """Reload a saved session and put every setting back in place."""
        path = filedialog.askopenfilename(filetypes=[("Session", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            session = load_session(path)
        except (ValueError, KeyError, TypeError) as exc:
            messagebox.showerror("Could not open session", str(exc))
            return
        self.seed_var.set(str(session.seed))
        if session.data_path and Path(session.data_path).exists():
            self.data.load(session.data_path)
            if session.text_column and session.label_column:
                self.data.dedup_var.set(session.drop_duplicates)
                self.data.text_var.set(session.text_column)
                self.data.label_var.set(session.label_column)
                self.data.apply_columns()
        elif session.data_path:
            messagebox.showwarning("Data file not found",
                                   f"{session.data_path}\nOpen the data file again from tab 1.")
        self.appstate.config = session.config
        self.cleaning.show_config(session.config)
        if session.settings:
            self.experiment.show_settings(session.settings)
        self.appstate.emit("config")
        self.set_status(f"Session opened: {Path(path).name}")

    def show_tab(self, name: str) -> None:
        """Switch to the tab called name."""
        self.tabs.set(name)
        self._tab_changed()

    def _theme(self, value: str) -> None:
        """Switch between light and dark mode."""
        ctk.set_appearance_mode(value.lower())

    def _scale(self, value: str) -> None:
        """Make all widgets bigger or smaller."""
        ctk.set_widget_scaling(SCALES[value])
        self.after(50, self._fit_top)

    def _fit_top(self, _event: object = None) -> None:
        """Hide the subtitle when the top bar is too narrow for it, so no button gets squeezed."""
        self.top.update_idletasks()
        others = sum(w.winfo_reqwidth() for w in self.top.winfo_children() if w is not self.subtitle) + 120
        if self.top.winfo_width() - others < self.subtitle.winfo_reqwidth():
            self.subtitle.grid_remove()
        else:
            self.subtitle.grid()


def run() -> None:
    """Open the main window."""
    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("blue")
    app = AraPrepLabApp()
    app.mainloop()
