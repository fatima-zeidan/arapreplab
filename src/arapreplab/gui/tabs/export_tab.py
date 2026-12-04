"""Tab 6: final model, prediction, and reproducible exports."""
from __future__ import annotations

from pathlib import Path
from tkinter import filedialog, messagebox
from typing import TYPE_CHECKING

import customtkinter as ctk

from ...core.final_model import check_model, train_final
from ...core.seed import set_global_seed
from ...io.loaders import save_table
from ...io.reports import build_report, write_capsule, write_json
from ..rtl import set_textbox
from ..worker import BackgroundTask
from .. import help_text
from ..rtl import plot_text
from ..widgets import FONT, FONT_SMALL, PRIMARY, SECONDARY, PlotFrame, header, hint, tip

if TYPE_CHECKING:
    from ...core.final_model import FinalModel, ModelCheck
    from ..app import AraPrepLabApp


class ExportTab:
    def __init__(self, parent: ctk.CTkFrame, app: AraPrepLabApp) -> None:
        self.app = app
        self.state = app.appstate
        # same width for both halves, so a long label on the left can't push the buttons off screen
        parent.grid_columnconfigure(0, weight=1, uniform="half")
        parent.grid_columnconfigure(1, weight=1, uniform="half")
        parent.grid_rowconfigure(2, weight=1)
        header(parent, "6. Predict & export").grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 0))
        hint(parent, "Train the final model with the current cleaning configuration, try it on new sentences, and "
                     "export everything needed to reproduce your results.").grid(
            row=1, column=0, columnspan=2, sticky="w", padx=12)

        left = ctk.CTkFrame(parent)
        left.grid(row=2, column=0, sticky="nsew", padx=(12, 6), pady=10)
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(5, weight=1)
        row0 = ctk.CTkFrame(left, fg_color="transparent")
        row0.grid(row=0, column=0, sticky="w", padx=10, pady=10)
        self.train_btn = tip(ctk.CTkButton(row0, text="Train final model", fg_color=PRIMARY, command=self.train),
                             "Trains on all rows with the cleaning setup from tab 2 and the model from tab 3.")
        self.train_btn.pack(side="left")
        self.check_btn = tip(ctk.CTkButton(row0, text="Check the model (confusion matrix, mistakes)",
                                           fg_color=SECONDARY, command=self.check), help_text.EXPORT_TIPS["check"])
        self.check_btn.pack(side="left", padx=8)
        self.model_label = ctk.CTkLabel(left, text="No model trained yet.", anchor="w", justify="left",
                                        wraplength=560)
        self.model_label.grid(row=1, column=0, sticky="ew", padx=10)
        ctk.CTkLabel(left, text="Type or paste the texts to label, one per line:", anchor="w").grid(
            row=2, column=0, sticky="ew", padx=10, pady=(10, 0))
        self.input = ctk.CTkTextbox(left, font=FONT, height=110)
        self.input.grid(row=3, column=0, sticky="ew", padx=10, pady=(2, 8))
        self.input._textbox.tag_configure("rtl", justify="right")
        self.input._textbox.bind("<KeyRelease>", lambda _: self.input._textbox.tag_add("rtl", "1.0", "end"))
        ctk.CTkButton(left, text="Predict", fg_color=PRIMARY, command=self.predict).grid(row=4, column=0, sticky="w",
                                                                                       padx=10, pady=(0, 8))
        app.appstate.subscribe("data", self.clear)
        app.appstate.subscribe("config", self.clear)  # a new cleaning setup needs a new model
        self.out = ctk.CTkTextbox(left, font=FONT)
        self.out.grid(row=5, column=0, sticky="nsew", padx=10, pady=(0, 10))

        right = ctk.CTkFrame(parent)
        right.grid(row=2, column=1, sticky="nsew", padx=(6, 12), pady=10)
        ctk.CTkLabel(right, text="Save your work", font=("Arial", 14, "bold")).grid(row=0, column=0, sticky="w",
                                                                                     padx=10, pady=(10, 0))
        for i, (label, cmd, key) in enumerate([
            ("Export JSON report", self.export_json, "json"),
            ("Export session as Python script (every step you took)", self.export_script, "script"),
            ("Export session as Jupyter notebook", self.export_notebook, "notebook"),
            ("Export reproducibility capsule (environment + pip freeze)", self.export_capsule, "capsule"),
            ("Export cleaned dataset (CSV)", self.export_clean, "clean"),
            ("Save trained model (.joblib)", self.save_model, "model"),
        ], start=1):
            tip(ctk.CTkButton(right, text=label, command=cmd, anchor="w", width=380), help_text.EXPORT_TIPS[key]).grid(
                row=i, column=0, sticky="w", padx=10, pady=8)

    def clear(self) -> None:
        """Forget the old model's display when new data is loaded."""
        self.model_label.configure(text="No model trained yet.")
        set_textbox(self.out, "")

    def train(self) -> None:
        """Train the final model on all rows with the current configuration."""
        if not self.state.ready:
            messagebox.showinfo("No data", "Load data in tab 1 first.")
            return
        st = self.state
        model = st.settings.model if st.settings else "svm"
        features = st.settings.features if st.settings else "word_1_2"
        seed = set_global_seed(self.app.get_seed())
        texts, labels, cfg = st.texts(), st.labels(), st.config
        self._train_params = {"model": model, "features": features, "seed": seed}
        self._train_gen = self.state.generation
        self.train_btn.configure(state="disabled", text="Training…")
        BackgroundTask(self.app, lambda p, s: train_final(texts, labels, cfg, model, features, seed),
                       on_done=self.trained, on_error=self.failed).start()

    def trained(self, fm: FinalModel) -> None:
        """Keep the trained model and show what it was trained with."""
        self.train_btn.configure(state="normal", text="Train final model")
        if not self.state.is_current(self._train_gen):
            self.app.set_status("Training finished, but you opened other data meanwhile, so its result was dropped.")
            return
        self.state.final_model = fm
        self.state.log.add("train", **self._train_params)
        self.app.set_status("Final model trained. Type sentences on the left and press Predict.")
        self.show_model(fm)

    def show_model(self, fm: FinalModel) -> None:
        """Say which model is ready and how it cleans text."""
        self.model_label.configure(text=f"Model: {fm.model}, features: {fm.features}\nCleaning: {fm.config.label()}")

    def failed(self, message: str) -> None:
        """Report an error or a cancelled run."""
        self.train_btn.configure(state="normal", text="Train final model")
        messagebox.showerror("Training failed", message.split("\n")[0])

    def check(self) -> None:
        """Predict every text from models that did not see it, then show the matrix and the mistakes."""
        if not self.state.ready:
            messagebox.showinfo("No data", "Load data in tab 1 first.")
            return
        st = self.state
        model = st.settings.model if st.settings else "svm"
        features = st.settings.features if st.settings else "word_1_2"
        seed = set_global_seed(self.app.get_seed())
        texts, labels, cfg = st.texts(), st.labels(), st.config
        self._check_params = {"model": model, "features": features, "seed": seed}
        self._check_gen = self.state.generation
        self.check_btn.configure(state="disabled", text="Checking…")
        BackgroundTask(self.app, lambda p, s: check_model(texts, labels, cfg, model, features, seed),
                       on_done=self.checked, on_error=self.check_failed).start()

    def check_failed(self, message: str) -> None:
        """Re-enable the button and show why the check failed."""
        self.check_btn.configure(state="normal", text="Check the model (confusion matrix, mistakes)")
        messagebox.showerror("Check failed", message.split("\n")[0])

    def checked(self, result: ModelCheck) -> None:
        """Open a window with the confusion matrix and the texts the model got wrong."""
        self.check_btn.configure(state="normal", text="Check the model (confusion matrix, mistakes)")
        if not self.state.is_current(self._check_gen):
            self.app.set_status("The model check finished, but you opened other data meanwhile, so its result was dropped.")
            return
        self.state.check = result
        self.state.log.add("check", **self._check_params)
        win = ctk.CTkToplevel(self.app)
        win.title("How the current setup does on texts it has not seen")
        win.geometry("1100x640")
        win.transient(self.app)
        self.check_window = win
        win.grid_columnconfigure(1, weight=1)
        win.grid_rowconfigure(1, weight=1)
        s = result.scores
        ctk.CTkLabel(win, text=f"Macro-F1 {s['f1_macro']:.3f}, accuracy {s['accuracy']:.3f}, "
                               f"{len(result.mistakes)} mistakes. Each text was predicted by a model trained on the "
                               f"other {result.n_splits - 1} folds.", font=FONT, anchor="w").grid(
            row=0, column=0, columnspan=2, sticky="ew", padx=12, pady=10)
        plot = PlotFrame(win, width=4.6, height=4.2)
        plot.grid(row=1, column=0, sticky="nsew", padx=(12, 6), pady=(0, 12))
        ax = plot.new_axes()
        ax.imshow(result.matrix, cmap="Blues")
        names = [plot_text(c) for c in result.classes]
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30 if len(names) > 3 else 0)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        top = max(max(r) for r in result.matrix) or 1
        for i, row in enumerate(result.matrix):
            for j, v in enumerate(row):
                ax.text(j, i, str(v), ha="center", va="center", color="white" if v > top / 2 else "black")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true label")
        ax.set_title("Confusion matrix")
        plot.draw()
        box = ctk.CTkTextbox(win, font=FONT_SMALL, wrap="word")
        box.grid(row=1, column=1, sticky="nsew", padx=(6, 12), pady=(0, 12))
        groups = {}
        for text, true, pred in result.mistakes:
            groups.setdefault((true, pred), []).append(text)
        lines = []
        for (true, pred), texts in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            lines.append(f"{true} predicted as {pred}: {len(texts)} texts")
            lines += [f"   {t}" for t in texts[:150]]
            if len(texts) > 150:
                lines.append(f"   ... and {len(texts) - 150} more")
            lines.append("")
        set_textbox(box, "\n".join(lines) or "No mistakes.")
        self.app.set_status(f"Check done: {len(result.mistakes)} mistakes out of {sum(map(sum, result.matrix))} texts.")

    def predict(self) -> None:
        """Predict a label for each line typed in the box."""
        fm = self.state.final_model
        if fm is None:
            messagebox.showinfo("No model", "Train the final model first.")
            return
        lines = [x for x in self.input.get("1.0", "end").split("\n") if x.strip()]
        if not lines:
            messagebox.showinfo("Nothing to predict", "Type at least one text in the box first.")
            return
        preds = fm.predict(lines)
        self.state.log.add("predict", texts=lines)
        self.app.set_status(f"Predicted {len(lines)} text(s).")
        set_textbox(self.out, "\n".join(f"{p}  ←  {t}" for t, p in zip(lines, preds)))

    def _ask(self, ext: str, name: str) -> str:
        """Ask where to save a file."""
        return filedialog.asksaveasfilename(defaultextension=ext, initialfile=name)

    def export_json(self) -> None:
        """Save the full JSON report of the last experiment."""
        r = self.state.result
        if r is None:
            messagebox.showinfo("Nothing to export", "Run an experiment first.")
            return
        path = self._ask(".json", "arapreplab_report.json")
        if path:
            st = self.state
            info = {"file": Path(st.data_path).name, "text_column": st.text_column, "label_column": st.label_column}
            report = build_report(r, info, st.audit.to_dict() if st.audit else None, st.log.to_list())
            if st.transformer is not None:
                report["bert_check"] = st.transformer.to_dict()
            write_json(report, path)
            messagebox.showinfo("Saved", path)

    def export_script(self) -> None:
        """Save every step taken so far as a Python script that runs without the app."""
        if not self.state.log.actions:
            messagebox.showinfo("Nothing to export", "Load data in tab 1 first.")
            return
        path = self._ask(".py", "arapreplab_session.py")
        if path:
            self.state.log.to_script(path)
            messagebox.showinfo("Saved", path)

    def export_notebook(self) -> None:
        """Save every step taken so far as a Jupyter notebook."""
        if not self.state.log.actions:
            messagebox.showinfo("Nothing to export", "Load data in tab 1 first.")
            return
        path = self._ask(".ipynb", "arapreplab_session.ipynb")
        if path:
            self.state.log.to_notebook(path)
            messagebox.showinfo("Saved", path)

    def export_capsule(self) -> None:
        """Save package versions and pip freeze output."""
        folder = filedialog.askdirectory(title="Choose a folder for the capsule")
        if folder:
            write_capsule(Path(folder) / "arapreplab_capsule", self.state.settings)
            messagebox.showinfo("Saved", str(Path(folder) / "arapreplab_capsule"))

    def export_clean(self) -> None:
        """Save the data with an extra column of cleaned text."""
        st = self.state
        if not st.ready:
            messagebox.showinfo("No data", "Load data first.")
            return
        path = self._ask(".csv", "cleaned_data.csv")
        if path:
            df = st.clean_frame().copy()
            df[st.text_column + "_clean"] = st.config.transform(df[st.text_column].astype(str))
            save_table(df, path)
            st.log.add("export_clean", path=path, text_column=st.text_column)
            messagebox.showinfo("Saved", path)

    def save_model(self) -> None:
        """Save the trained model with joblib."""
        if self.state.final_model is None:
            messagebox.showinfo("No model", "Train the final model first.")
            return
        path = self._ask(".joblib", "arapreplab_model.joblib")
        if path:
            self.state.final_model.save(path)
            self.state.log.add("save_model", path=path)
            messagebox.showinfo("Saved", path)
