"""Tab 3: run the preprocessing experiment in a worker thread."""
from __future__ import annotations

import time
from tkinter import messagebox
from typing import TYPE_CHECKING, Dict, List

import customtkinter as ctk

from ...core.experiment import ExperimentCancelled, ExperimentSettings, generate_configs, run_experiment
from ...core.models import FEATURE_LABELS, MODEL_LABELS
from ...core.normalize import STEP_ORDER, STEPS
from ...core.pipeline import NEGATION_KEY, STOPWORDS_KEY
from ...core.seed import set_global_seed
from ...core.stemming import STEMMER_LABELS
from ..rtl import set_textbox
from ..worker import BackgroundTask
from .. import help_text
from ..widgets import FONT, FONT_SMALL, PRIMARY, SECONDARY, header, hint, tip

if TYPE_CHECKING:
    from ...core.experiment import ExperimentResult
    from ..app import AraPrepLabApp

PRESETS = {"Quick check": ("5", "2"), "Standard": ("5", "5"), "Thorough": ("10", "5")}


def _inverse(d: Dict[str, str]) -> Dict[str, str]:
    """Swap keys and values of a dict."""
    return {v: k for k, v in d.items()}


class ExperimentTab:
    def __init__(self, parent: ctk.CTkFrame, app: AraPrepLabApp) -> None:
        self.app = app
        self.state = app.appstate
        self.task = None
        parent.grid_columnconfigure(1, weight=1)
        parent.grid_rowconfigure(2, weight=1)

        header(parent, "3. Which steps help on my data?").grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 0))
        hint(parent, "AraPrepLab trains a model with many cleaning combinations on the same cross-validation folds, then "
                     "estimates each step's effect from pairs that differ only in that step, with a corrected "
                     "t-test and Holm correction.").grid(row=1, column=0, columnspan=2, sticky="w", padx=12)

        left = ctk.CTkScrollableFrame(parent, width=330)
        left.grid(row=2, column=0, sticky="nsw", padx=(12, 6), pady=10)
        ctk.CTkLabel(left, text="How thorough?", font=("Arial", 14, "bold")).pack(anchor="w")
        self.preset_var = ctk.StringVar(value="Standard")
        tip(ctk.CTkSegmentedButton(left, values=list(PRESETS), variable=self.preset_var, command=self.use_preset),
            "Quick check: 5 folds x 2 repeats, for a first look. Standard: 5 x 5, the default and what the paper "
            "uses. Thorough: 10 x 5, steadier but about twice as slow.").pack(anchor="w", pady=(2, 10))
        ctk.CTkLabel(left, text="Steps to test", font=("Arial", 14, "bold")).pack(anchor="w")
        self.factor_vars = {}
        extra = {STOPWORDS_KEY: "Remove stopwords", NEGATION_KEY: "Mark negation"}
        for key in list(STEP_ORDER) + list(extra):
            label = STEPS[key].label_en if key in STEPS else extra[key]
            v = ctk.BooleanVar(value=True)
            text = help_text.STEP_TIPS.get(key) or help_text.EXTRA_TIPS["stopwords" if key == STOPWORDS_KEY
                                                                        else "negation"]
            tip(ctk.CTkCheckBox(left, text=label, variable=v, command=self.update_estimate), text).pack(
                anchor="w", pady=2)
            self.factor_vars[key] = v
        ctk.CTkLabel(left, text="Stemmers to test", font=("Arial", 14, "bold")).pack(anchor="w", pady=(10, 0))
        self.stem_vars = {}
        for key, lab in STEMMER_LABELS.items():
            v = ctk.BooleanVar(value=True)
            cb = ctk.CTkCheckBox(left, text=lab, variable=v, command=self.update_estimate)
            cb.pack(anchor="w", pady=2)
            if key == "none":
                cb.configure(state="disabled")
            self.stem_vars[key] = v

        ctk.CTkLabel(left, text="Advanced", font=("Arial", 14, "bold")).pack(anchor="w", pady=(14, 0))

        def option(label: str, values: List[str], default: str) -> ctk.StringVar:
            """Add a label and a drop-down menu with a tooltip, and return its variable."""
            tip(ctk.CTkLabel(left, text=f"{label}  (?)", font=FONT), help_text.EXPERIMENT_TIPS[label]).pack(
                anchor="w", pady=(8, 0))
            var = ctk.StringVar(value=default)
            tip(ctk.CTkOptionMenu(left, values=values, variable=var, command=lambda _: self._options_changed(),
                                  width=280), help_text.EXPERIMENT_TIPS[label]).pack(anchor="w")
            return var

        self.design_var = option("Design", ["screening", "factorial"], "screening")
        self.model_var = option("Model", list(MODEL_LABELS.values()), MODEL_LABELS["svm"])
        self.feat_var = option("Features", list(FEATURE_LABELS.values()), FEATURE_LABELS["word_1_2"])
        self.metric_var = option("Metric", ["f1_macro", "balanced_accuracy", "accuracy"], "f1_macro")
        self.splits_var = option("Folds", ["3", "5", "10"], "5")
        self.repeats_var = option("Repeats", ["1", "2", "3", "5", "10"], "5")

        right = ctk.CTkFrame(parent)
        right.grid(row=2, column=1, sticky="nsew", padx=(6, 12), pady=10)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(4, weight=1)
        self.estimate = ctk.CTkLabel(right, text="", font=FONT, anchor="w", justify="left")
        self.estimate.grid(row=0, column=0, sticky="ew", padx=10, pady=8)
        btns = ctk.CTkFrame(right, fg_color="transparent")
        btns.grid(row=1, column=0, sticky="w", padx=10)
        self.run_btn = ctk.CTkButton(btns, text="▶ Run experiment", fg_color=PRIMARY, height=36,
                                     font=("Arial", 14, "bold"), command=self.run)
        self.run_btn.pack(side="left")
        self.cancel_btn = ctk.CTkButton(btns, text="Cancel", fg_color=SECONDARY, height=36, state="disabled",
                                        command=self.cancel)
        self.cancel_btn.pack(side="left", padx=8)
        self.progress = ctk.CTkProgressBar(right)
        self.progress.set(0)
        self.progress.grid(row=2, column=0, sticky="ew", padx=10, pady=10)
        self.status = ctk.CTkLabel(right, text="Ready. Press Run experiment when the settings look right.", font=FONT_SMALL,
                                   anchor="w")
        self.status.grid(row=3, column=0, sticky="ew", padx=10)
        self.log = ctk.CTkTextbox(right, font=FONT_SMALL, wrap="word")
        self.log.grid(row=4, column=0, sticky="nsew", padx=10, pady=10)
        self.update_estimate()

    def use_preset(self, name: str) -> None:
        """Set folds and repeats from one of the three presets."""
        self.splits_var.set(PRESETS[name][0])
        self.repeats_var.set(PRESETS[name][1])
        self.update_estimate()

    def _options_changed(self) -> None:
        """Keep the preset buttons in step with the folds and repeats menus."""
        pair = (self.splits_var.get(), self.repeats_var.get())
        match = [k for k, v in PRESETS.items() if v == pair]
        self.preset_var.set(match[0] if match else "")
        self.update_estimate()

    def read_settings(self) -> ExperimentSettings:
        """Build ExperimentSettings from the widgets."""
        return ExperimentSettings(
            factors=tuple(k for k, v in self.factor_vars.items() if v.get()),
            stemmers=tuple(k for k, v in self.stem_vars.items() if v.get()),
            design=self.design_var.get(),
            model=_inverse(MODEL_LABELS)[self.model_var.get()],
            features=_inverse(FEATURE_LABELS)[self.feat_var.get()],
            n_splits=int(self.splits_var.get()),
            n_repeats=int(self.repeats_var.get()),
            metric=self.metric_var.get(),
            seed=self.app.get_seed(),
        )

    def show_settings(self, s: ExperimentSettings) -> None:
        """Put saved settings back into the widgets."""
        for k, v in self.factor_vars.items():
            v.set(k in s.factors)
        for k, v in self.stem_vars.items():
            v.set(k in s.stemmers)
        self.design_var.set(s.design)
        self.model_var.set(MODEL_LABELS.get(s.model, MODEL_LABELS["svm"]))
        self.feat_var.set(FEATURE_LABELS.get(s.features, FEATURE_LABELS["word_1_2"]))
        self.metric_var.set(s.metric)
        self.splits_var.set(str(s.n_splits))
        self.repeats_var.set(str(s.n_repeats))
        self._options_changed()

    def update_estimate(self) -> None:
        """Show how many configurations and model fits the current settings need."""
        try:
            s = self.read_settings()
            n = len(generate_configs(s))
            fits = n * s.n_splits * s.n_repeats
            self.estimate.configure(text=f"{n} cleaning setups × {s.n_splits * s.n_repeats} train/test rounds = "
                                         f"{fits} model fits", text_color=("gray10", "gray90"))
        except ValueError as exc:
            self.estimate.configure(text=str(exc), text_color="#C8553D")

    def _log(self, line: str) -> None:
        """Append a line to the log box."""
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def run(self) -> None:
        """Start the work in a background thread."""
        if not self.state.ready:
            messagebox.showinfo("No data", "Load data and choose columns in tab 1 first.")
            return
        busy = self.app.busy_with()
        if busy:
            messagebox.showinfo("Please wait", f"{busy.capitalize()} is still running. Let it finish or cancel it "
                                               "first.")
            return
        try:
            settings = self.read_settings()
            generate_configs(settings)
        except ValueError as exc:
            messagebox.showerror("Settings", str(exc))
            return
        if not settings.factors and len(settings.stemmers) < 2:
            messagebox.showerror("Settings", "Select at least one step or stemmer to test.")
            return
        set_global_seed(settings.seed)
        texts, labels = self.state.texts(), self.state.labels()
        self._gen = self.state.generation
        self.state.settings = settings
        self.run_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.progress.set(0)
        self.t0 = time.perf_counter()
        self._log(f"Started: {len(texts)} documents, design={settings.design}, model={settings.model}, "
                  f"seed={settings.seed}")
        self.task = BackgroundTask(
            self.app,
            lambda progress, stop: run_experiment(texts, labels, settings, progress, stop),
            on_done=self.finished, on_error=self.failed, on_progress=self.on_progress,
        ).start()
        self.app.set_status("Experiment running. You can look at other tabs meanwhile.")

    def on_progress(self, done: int, total: int, message: str) -> None:
        """Update the progress bar and time estimate."""
        self.progress.set(done / max(total, 1))
        el = time.perf_counter() - self.t0
        eta = el / max(done, 1) * (total - done)
        self.status.configure(text=f"{done}/{total} fits  •  {el:.0f}s elapsed  •  ~{eta:.0f}s left  •  {message[:70]}")

    def cancel(self) -> None:
        """Ask the running experiment to stop."""
        if self.task:
            self.task.cancel()
            self.status.configure(text="Cancelling…")

    def _reset(self) -> None:
        """Re-enable the run button after a run ends."""
        self.run_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")

    def finished(self, result: ExperimentResult) -> None:
        """Store the result and switch to the Results tab."""
        self._reset()
        self.progress.set(1)
        if not self.state.is_current(self._gen):
            self.status.configure(text="Dropped: the data changed during the run")
            self.app.set_status("The experiment finished, but you opened other data meanwhile, so its result was dropped.")
            return
        self.state.result = result
        self.state.log.add("experiment", settings=result.settings.to_dict())
        self.status.configure(text=f"Finished in {result.runtime_s:.1f}s")
        m = result.settings.metric
        self._log(f"Finished in {result.runtime_s:.1f}s. Best: {result.best.config.label()} "
                  f"({m}={result.best.mean(m):.3f}); raw text: {result.baseline.mean(m):.3f}")
        for w in result.warnings:
            self._log("Warning: " + w)
        self.state.emit("result")
        self.app.show_tab("4 Results")
        clear = sum(e.verdict != "no clear effect" for e in result.effects)
        self.app.set_status(f"Experiment finished in {result.runtime_s:.0f}s: {clear} clear effect(s). Read the summary at the top of this tab.")

    def failed(self, message: str) -> None:
        """Report an error or a cancelled run."""
        self._reset()
        if message.startswith(ExperimentCancelled.__name__):
            self.status.configure(text="Cancelled")
            self._log("Cancelled by user.")
            self.app.set_status("Experiment cancelled.")
            return
        self.status.configure(text="Failed")
        self._log(message)
        messagebox.showerror("Experiment failed", message.split("\n")[0])

    def refresh(self) -> None:
        """Redraw this tab from the shared state."""
        set_textbox(self.log, "", rtl=False)
