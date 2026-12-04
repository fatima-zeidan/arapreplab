"""Tab 5: topic modelling on the current configuration."""
from __future__ import annotations

from tkinter import messagebox
from typing import TYPE_CHECKING

import customtkinter as ctk

from ...core.seed import set_global_seed
from ...core.topics import fit_topics
from ..rtl import plot_text, set_textbox
from ..worker import BackgroundTask
from ..widgets import FONT, PRIMARY, PlotFrame, header, hint, tip

if TYPE_CHECKING:
    from ...core.topics import TopicResult
    from ..app import AraPrepLabApp


class TopicsTab:
    def __init__(self, parent: ctk.CTkFrame, app: AraPrepLabApp) -> None:
        self.app = app
        self.state = app.appstate
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_columnconfigure(1, weight=1)
        parent.grid_rowconfigure(3, weight=1)
        header(parent, "5. Topics").grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 0))
        hint(parent, "Finds the main themes in the texts using the current cleaning configuration (tab 2). Very "
                     "common words are left out, and stems are shown as the word they most often come from.").grid(
            row=1, column=0, columnspan=2, sticky="w", padx=12)
        bar = ctk.CTkFrame(parent, fg_color="transparent")
        bar.grid(row=2, column=0, columnspan=2, sticky="w", padx=12, pady=8)
        ctk.CTkLabel(bar, text="Topics:").pack(side="left")
        self.k_var = ctk.StringVar(value="5")
        ctk.CTkOptionMenu(bar, values=[str(k) for k in range(2, 16)], variable=self.k_var, width=70).pack(side="left", padx=6)
        ctk.CTkLabel(bar, text="Method:").pack(side="left", padx=(12, 0))
        self.method_var = ctk.StringVar(value="nmf")
        ctk.CTkSegmentedButton(bar, values=["nmf", "lda"], variable=self.method_var).pack(side="left", padx=6)
        self.btn = tip(ctk.CTkButton(bar, text="Find topics", fg_color=PRIMARY, command=self.run),
                       "NMF usually gives clearer topics on short texts. LDA is the classic choice. Try 4 to 8 topics.")
        self.btn.pack(side="left", padx=12)
        self.cfg_label = ctk.CTkLabel(bar, text="", anchor="w", justify="left", wraplength=700)
        self.cfg_label.pack(side="left", padx=8)
        self.box = ctk.CTkTextbox(parent, font=FONT, wrap="word")
        self.box.grid(row=3, column=0, sticky="nsew", padx=(12, 6), pady=(0, 12))
        self.plot = PlotFrame(parent, width=5, height=4)
        self.plot.grid(row=3, column=1, sticky="nsew", padx=(6, 12), pady=(0, 12))
        self.plot.placeholder("The number of texts per topic\nwill show here.")
        app.appstate.subscribe("config", self.show_config)
        app.appstate.subscribe("data", self.clear)
        self.show_config()

    def clear(self) -> None:
        """Empty the tab when new data is loaded."""
        set_textbox(self.box, "")
        self.plot.placeholder("The number of texts per topic\nwill show here.")

    def show_config(self) -> None:
        """Set the checkboxes from a PreprocessConfig."""
        self.cfg_label.configure(text=f"Cleaning: {self.state.config.label()}")

    def run(self) -> None:
        """Start the work in a background thread."""
        if not self.state.ready:
            messagebox.showinfo("No data", "Load data in tab 1 first.")
            return
        seed = set_global_seed(self.app.get_seed())
        texts, cfg = self.state.texts(), self.state.config
        k, method = int(self.k_var.get()), self.method_var.get()
        self._params = {"n_topics": k, "method": method, "seed": seed}
        self._gen = self.state.generation
        self.btn.configure(state="disabled", text="Working…")
        BackgroundTask(self.app, lambda p, s: fit_topics(texts, cfg, k, method, seed=seed),
                       on_done=self.done, on_error=self.failed).start()

    def done(self, result: TopicResult) -> None:
        """Show the topics and the documents-per-topic chart."""
        self.btn.configure(state="normal", text="Find topics")
        if not self.state.is_current(self._gen):
            self.app.set_status("Finding topics finished, but you opened other data meanwhile, so its result was dropped.")
            return
        self.state.topics = result
        self.state.log.add("topics", **self._params)
        self.app.set_status(f"Found {len(result.topics)} topics.")
        self.show(result)

    def show(self, result: TopicResult) -> None:
        """Draw the topic list and the texts-per-topic chart."""
        lines = []
        for t in result.topics:
            lines.append(f"Topic {t.index + 1}  ({t.n_docs} texts)")
            lines.append("، ".join(t.words))
            lines.append("")
        set_textbox(self.box, "\n".join(lines))
        ax = self.plot.new_axes()
        labels = [f"T{t.index + 1}  " + plot_text(" ".join(t.words[:2])) for t in result.topics]
        ax.barh(labels[::-1], [t.n_docs for t in result.topics][::-1], color="#4C78A8")
        ax.set_xlabel("texts")
        ax.set_title("Texts per topic")
        self.plot.draw()

    def failed(self, message: str) -> None:
        """Report an error or a cancelled run."""
        self.btn.configure(state="normal", text="Find topics")
        messagebox.showerror("Topics failed", message.split("\n")[0])
