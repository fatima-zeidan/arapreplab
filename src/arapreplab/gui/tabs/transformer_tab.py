"""Tab 7: optional comparison with a pretrained Arabic BERT model."""
from __future__ import annotations

import time
from tkinter import filedialog, messagebox
from typing import TYPE_CHECKING

import customtkinter as ctk

from ...core import transformer as tr
from ...core.experiment import ExperimentCancelled
from ...core.seed import set_global_seed
from ..rtl import set_textbox
from ..worker import BackgroundTask
from ..widgets import BAD, FONT, FONT_SMALL, GOOD, MUTED, NEUTRAL, PRIMARY, SECONDARY, PlotFrame, card, header, hint, tip

if TYPE_CHECKING:
    from ...core.transformer import TransformerComparison
    from ..app import AraPrepLabApp

LOCAL = "Local folder…"


class TransformerTab:
    def __init__(self, parent: ctk.CTkFrame, app: AraPrepLabApp) -> None:
        self.app = app
        self.state = app.appstate
        self.task = None
        self.local_path = ""
        parent.grid_columnconfigure(1, weight=1)
        parent.grid_rowconfigure(2, weight=1)
        header(parent, "7. Would a BERT model do better? (optional)").grid(row=0, column=0, columnspan=2,
                                                                           sticky="w", padx=12, pady=(10, 0))
        hint(parent, "Compares your current cleaning setup (TF-IDF) with a pretrained Arabic BERT model, on the same "
                     "folds and with the same test as tab 4. The model is downloaded once (about 500 MB) and then "
                     "works offline.").grid(row=1, column=0, columnspan=2, sticky="w", padx=12)

        left = card(parent, "Settings")
        left.grid(row=2, column=0, sticky="nsw", padx=(12, 6), pady=10)
        self.names = {v["label"]: k for k, v in tr.TRANSFORMERS.items()}
        ctk.CTkLabel(left, text="BERT model", font=FONT).pack(anchor="w", padx=12, pady=(8, 0))
        self.model_var = ctk.StringVar(value=tr.TRANSFORMERS["camelbert_mix"]["label"])
        tip(ctk.CTkOptionMenu(left, values=list(self.names) + [LOCAL], variable=self.model_var, width=330,
                              command=self._model_changed), "CAMeLBERT-Mix is a good default for dialect text. "
            "AraBERT suits MSA news and reviews. MARBERTv2 was trained on tweets. 'Local folder' uses a model "
            "you already have on disk.").pack(anchor="w", padx=12)
        self.local_label = ctk.CTkLabel(left, text="", font=FONT_SMALL, text_color=MUTED, wraplength=320,
                                        justify="left")
        self.local_label.pack(anchor="w", padx=12)
        ctk.CTkLabel(left, text="Longest text, in tokens", font=FONT).pack(anchor="w", padx=12, pady=(10, 0))
        self.len_var = ctk.StringVar(value="128")
        tip(ctk.CTkSegmentedButton(left, values=["64", "128", "256"], variable=self.len_var),
            "Longer texts are cut to this length. 128 fits most tweets and reviews; 64 is twice as fast.").pack(
            anchor="w", padx=12)
        self.offline_var = ctk.BooleanVar(value=False)
        tip(ctk.CTkCheckBox(left, text="Offline only (no download)", variable=self.offline_var),
            "Use only models already on this computer. Tick it when there is no internet.").pack(
            anchor="w", padx=12, pady=(12, 0))
        self.setup_label = ctk.CTkLabel(left, text="", font=FONT_SMALL, wraplength=320, justify="left")
        self.setup_label.pack(anchor="w", padx=12, pady=(14, 4))
        self.run_btn = ctk.CTkButton(left, text="▶ Compare", fg_color=PRIMARY, command=self.run)
        self.run_btn.pack(anchor="w", padx=12, pady=(8, 4))
        self.cancel_btn = ctk.CTkButton(left, text="Cancel", fg_color=SECONDARY, state="disabled",
                                        command=self.cancel)
        self.cancel_btn.pack(anchor="w", padx=12, pady=(0, 12))
        if not tr.is_available():
            self.run_btn.configure(state="disabled")
            ctk.CTkLabel(left, text='Needs torch and transformers:\npip install "arapreplab[bert]"',
                         text_color=BAD, justify="left", font=FONT_SMALL).pack(anchor="w", padx=12, pady=(0, 12))

        right = ctk.CTkFrame(parent)
        right.grid(row=2, column=1, sticky="nsew", padx=(6, 12), pady=10)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(3, weight=1)
        self.progress = ctk.CTkProgressBar(right)
        self.progress.set(0)
        self.progress.grid(row=0, column=0, sticky="ew", padx=10, pady=(12, 4))
        self.status = ctk.CTkLabel(right, text="Not run yet.", font=FONT_SMALL, anchor="w")
        self.status.grid(row=1, column=0, sticky="ew", padx=10)
        self.verdict = ctk.CTkLabel(right, text="", font=("Arial", 16, "bold"), anchor="w", justify="left",
                                    wraplength=700)
        self.verdict.grid(row=2, column=0, sticky="ew", padx=10, pady=(8, 0))
        self.plot = PlotFrame(right, width=6, height=3.4)
        self.plot.grid(row=3, column=0, sticky="nsew", padx=10, pady=8)
        self.plot.placeholder("The scores of both models on each fold\nwill show here.")
        self.details = ctk.CTkTextbox(right, font=FONT_SMALL, height=110, wrap="word")
        self.details.grid(row=4, column=0, sticky="ew", padx=10, pady=(0, 10))
        app.appstate.subscribe("config", self.show_setup)
        app.appstate.subscribe("data", self.show_setup)
        app.appstate.subscribe("data", self.clear)
        self.show_setup()

    def clear(self) -> None:
        """Empty the result area when new data is loaded."""
        self.progress.set(0)
        self.status.configure(text="Not run yet.")
        self.verdict.configure(text="")
        self.plot.placeholder("The scores of both models on each fold\nwill show here.")
        set_textbox(self.details, "", rtl=False)

    def _model_changed(self, value: str) -> None:
        if value == LOCAL:
            folder = filedialog.askdirectory(title="Folder with a Hugging Face model (config.json, weights, tokenizer)")
            if folder:
                self.local_path = folder
                self.local_label.configure(text=folder)
            else:
                self.model_var.set(tr.TRANSFORMERS["camelbert_mix"]["label"])
                self.local_label.configure(text="")
        else:
            self.local_label.configure(text="")

    def model_id(self) -> str:
        """The model key, Hugging Face name or local folder chosen in the menu."""
        value = self.model_var.get()
        return self.local_path if value == LOCAL else self.names[value]

    def show_setup(self) -> None:
        """Say which TF-IDF setup BERT will be compared with."""
        self.setup_label.configure(text=f"TF-IDF side: {self.state.config.label()}\n"
                                        "(change it in tab 2, or with 'Use best configuration' in tab 4)")

    def run(self) -> None:
        """Start the comparison in a background thread."""
        if not self.state.ready:
            messagebox.showinfo("No data", "Load data and choose columns in tab 1 first.")
            return
        model = self.model_id()
        if not model:
            messagebox.showinfo("No model", "Choose a model, or a folder that holds one.")
            return
        settings = self.app.experiment.read_settings()
        set_global_seed(settings.seed)
        texts, labels, cfg = self.state.texts(), self.state.labels(), self.state.config
        max_len, offline = int(self.len_var.get()), self.offline_var.get()
        self._gen = self.state.generation
        self._params = {"model": model, "config": cfg.to_dict(), "settings": settings.to_dict(),
                        "max_length": max_len, "offline": offline}
        self.run_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.progress.set(0)
        self.t0 = time.perf_counter()
        self.status.configure(text="Loading the model. The first time, it is downloaded, which can take a few minutes.")
        self.app.set_status("BERT check running…")
        self.task = BackgroundTask(
            self.app, lambda p, s: tr.compare_with_transformer(texts, labels, model, cfg, settings, max_len,
                                                               local_files_only=offline, progress=p,
                                                               should_stop=s),
            on_done=self.finished, on_error=self.failed, on_progress=self.on_progress).start()

    def on_progress(self, done: int, total: int, message: str) -> None:
        """Update the progress bar and the time left."""
        self.progress.set(done / max(total, 1))
        el = time.perf_counter() - self.t0
        eta = el / max(done, 1) * (total - done)
        self.status.configure(text=f"{message}  •  {el:.0f}s so far  •  about {eta:.0f}s left")

    def cancel(self) -> None:
        """Ask the comparison to stop."""
        if self.task:
            self.task.cancel()
            self.status.configure(text="Cancelling…")

    def _reset(self) -> None:
        self.run_btn.configure(state="normal" if tr.is_available() else "disabled")
        self.cancel_btn.configure(state="disabled")

    def finished(self, result: TransformerComparison) -> None:
        """Show the verdict, the fold scores and the details."""
        self._reset()
        self.progress.set(1)
        if not self.state.is_current(self._gen):
            self.status.configure(text="Dropped: the data changed during the run.")
            self.app.set_status("The BERT check finished, but you opened other data meanwhile, so its result was dropped.")
            return
        self.state.transformer = result
        self.state.log.add("transformer", **self._params)
        m = result.metric
        t = result.test
        color = {"BERT is better": GOOD, "TF-IDF is better": BAD}.get(result.verdict, NEUTRAL)
        self.verdict.configure(text_color=color, text=(
            f"{result.verdict[0].upper() + result.verdict[1:]}: BERT {result.mean('bert'):.3f} vs TF-IDF {result.mean('tfidf'):.3f} "
            f"({m}), difference {t['mean_diff']:+.3f}, p = {t['p_value']:.3f}"))
        self.status.configure(text=f"Finished in {result.runtime_s:.0f}s (BERT vectors took {result.embed_seconds:.0f}s).")
        self.app.set_status(f"BERT check finished: {result.verdict}.")
        ax = self.plot.new_axes()
        bp = ax.boxplot([result.tfidf_folds[m], result.bert_folds[m]], patch_artist=True, widths=0.5)
        for patch, c in zip(bp["boxes"], ["#4C78A8", "#F58518"]):
            patch.set_facecolor(c)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["TF-IDF (your setup)", "BERT + logistic regression"])
        ax.set_ylabel(f"{m} on each test fold")
        ax.set_title("Scores on the same folds")
        self.plot.draw()
        lines = [f"Model: {result.model}",
                 f"TF-IDF setup: {result.tfidf_label}",
                 f"95% CI of the difference: {t['ci_low']:+.3f} to {t['ci_high']:+.3f}, over "
                 f"{len(result.bert_folds[m])} folds. p below 0.05 means the gap is unlikely to be luck.",
                 "BERT is used frozen, with a logistic regression on top. Fine-tuning the whole model can score "
                 "higher, but needs a GPU and much more time."] + [f"Warning: {w}" for w in result.warnings]
        set_textbox(self.details, "\n".join(lines), rtl=False)

    def failed(self, message: str) -> None:
        """Explain what went wrong, in plain words where we can."""
        self._reset()
        if message.startswith(ExperimentCancelled.__name__):
            self.status.configure(text="Cancelled.")
            self.app.set_status("BERT check cancelled.")
            return
        self.status.configure(text="Failed.")
        self.app.set_status("BERT check failed.")
        first = message.split("\n")[0]
        if any(w in message for w in ("ConnectError", "ConnectionError", "offline", "LocalEntryNotFound",
                                      "couldn't connect", "Max retries")):
            first = ("The model could not be downloaded and is not on this computer yet. Connect to the internet "
                     "once and run it again, or choose a local folder that holds the model.")
        messagebox.showerror("BERT check failed", first)
