"""Tab 2: choose cleaning steps and preview their effect."""
from __future__ import annotations

from tkinter import messagebox
from typing import TYPE_CHECKING

import customtkinter as ctk

from ...core.normalize import STEP_ORDER, STEPS
from ...core.pipeline import PreprocessConfig
from ...core.stemming import STEMMER_LABELS
from ..rtl import set_textbox, widget_text
from .. import help_text
from ..widgets import FONT, FONT_SMALL, MUTED, PRIMARY, SECONDARY, header, hint, tip

if TYPE_CHECKING:
    from ..app import AraPrepLabApp


class CleaningTab:
    def __init__(self, parent: ctk.CTkFrame, app: AraPrepLabApp) -> None:
        self.app = app
        self.state = app.appstate
        parent.grid_columnconfigure(1, weight=1)
        parent.grid_rowconfigure(2, weight=1)

        header(parent, "2. Choose cleaning steps").grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 0))
        hint(parent, "Tick steps and press Preview to see before/after. This configuration is used for topics and "
                     "the final model. The Experiment tab tests which steps actually help.").grid(
            row=1, column=0, columnspan=2, sticky="w", padx=12)

        left = ctk.CTkScrollableFrame(parent, width=330)
        left.grid(row=2, column=0, sticky="nsw", padx=(12, 6), pady=10)
        self.vars = {}
        for key in STEP_ORDER:
            step = STEPS[key]
            v = ctk.BooleanVar(value=False)
            tip(ctk.CTkCheckBox(left, text=f"{step.label_en}", variable=v, font=FONT),
                help_text.STEP_TIPS.get(key, step.label_en)).pack(anchor="w", pady=(6, 0))
            ctk.CTkLabel(left, text=widget_text(f"{step.label_ar}   ({step.example})"), font=FONT_SMALL,
                         text_color=MUTED).pack(anchor="w", padx=28)
            self.vars[key] = v
        self.stop_var = ctk.BooleanVar(value=False)
        tip(ctk.CTkCheckBox(left, text="Remove stopwords", variable=self.stop_var, font=FONT),
            help_text.EXTRA_TIPS["stopwords"]).pack(anchor="w", pady=(10, 0))
        ctk.CTkLabel(left, text=widget_text("حذف الكلمات الشائعة، مع إبقاء أدوات النفي"), font=FONT_SMALL,
                     text_color=MUTED).pack(anchor="w", padx=28)
        tip(ctk.CTkLabel(left, text="Stemmer  (?)", font=FONT), help_text.EXTRA_TIPS["stemmer"]).pack(anchor="w", pady=(12, 2))
        self.stem_var = ctk.StringVar(value="none")
        for key, lab in STEMMER_LABELS.items():
            ctk.CTkRadioButton(left, text=lab, value=key, variable=self.stem_var).pack(anchor="w", pady=2)
        self.neg_var = ctk.BooleanVar(value=False)
        tip(ctk.CTkCheckBox(left, text="Mark negation", variable=self.neg_var, font=FONT),
            help_text.EXTRA_TIPS["negation"]).pack(anchor="w", pady=(12, 0))
        ctk.CTkLabel(left, text=widget_text("تعليم الكلمتين بعد أدوات النفي مثل مش، ما، لا، لم"), font=FONT_SMALL,
                     text_color=MUTED).pack(anchor="w", padx=28)
        btns = ctk.CTkFrame(left, fg_color="transparent")
        btns.pack(anchor="w", pady=12)
        ctk.CTkButton(btns, text="All", width=60, command=lambda: self._set_all(True)).pack(side="left")
        ctk.CTkButton(btns, text="None", width=60, command=lambda: self._set_all(False)).pack(side="left", padx=6)
        tip(ctk.CTkButton(left, text="Preview", fg_color=SECONDARY, command=self.preview),
            "Shows the first texts before and after the ticked steps.").pack(anchor="w", pady=4)
        tip(ctk.CTkButton(left, text="Use this configuration", fg_color=PRIMARY, command=self.use_config),
            "Topics, the final model and the BERT check will use these steps.").pack(anchor="w", pady=4)

        right = ctk.CTkFrame(parent)
        right.grid(row=2, column=1, sticky="nsew", padx=(6, 12), pady=10)
        right.grid_rowconfigure(1, weight=1)
        right.grid_columnconfigure(0, weight=1)
        self.stats = ctk.CTkLabel(right, text="", font=FONT, anchor="w")
        self.stats.grid(row=0, column=0, sticky="ew", padx=8, pady=4)
        self.box = ctk.CTkTextbox(right, font=FONT, wrap="word")
        self.box.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))
        self.current = ctk.CTkLabel(right, text="Current configuration: Raw text (no cleaning)", font=FONT_SMALL,
                                    anchor="w")
        self.current.grid(row=2, column=0, sticky="ew", padx=8, pady=(0, 8))

    def _set_all(self, value: bool) -> None:
        """Tick or untick every cleaning step."""
        for v in self.vars.values():
            v.set(value)
        self.stop_var.set(value)
        self.neg_var.set(value)

    def read_config(self) -> PreprocessConfig:
        """Build a PreprocessConfig from the checkboxes."""
        return PreprocessConfig(steps=tuple(k for k, v in self.vars.items() if v.get()),
                                stopwords=self.stop_var.get(), stemmer=self.stem_var.get(),
                                negation=self.neg_var.get())

    def show_config(self, cfg: PreprocessConfig) -> None:
        """Set the checkboxes from a PreprocessConfig."""
        for k, v in self.vars.items():
            v.set(k in cfg.steps)
        self.stop_var.set(cfg.stopwords)
        self.neg_var.set(cfg.negation)
        self.stem_var.set(cfg.stemmer)
        self.current.configure(text=f"Current configuration: {cfg.label()}")

    def preview(self) -> None:
        """Show before/after for the first texts and how much the vocabulary shrinks."""
        if not self.state.ready:
            messagebox.showinfo("No data", "Load data and choose columns in tab 1 first.")
            return
        cfg = self.read_config()
        texts = self.state.texts()
        sample = texts[:10]
        lines = []
        for t in sample:
            lines += [f"قبل: {t}", f"بعد: {cfg.apply(t)}", ""]
        set_textbox(self.box, "\n".join(lines))
        n = min(len(texts), 3000)
        raw_vocab = len({w for t in texts[:n] for w in t.split()})
        new_vocab = len({w for t in cfg.transform(texts[:n]) for w in t.split()})
        red = 1 - new_vocab / raw_vocab if raw_vocab else 0
        change = f"{red:.0%} smaller" if red >= 0 else f"{-red:.0%} larger, since negation marking adds NEG_ words"
        self.stats.configure(text=f"Vocabulary: {raw_vocab} → {new_vocab} distinct words ({change}) "
                                  f"on the first {n} texts")

    def use_config(self) -> None:
        """Make the ticked steps the current configuration."""
        cfg = self.read_config()
        self.state.config = cfg
        self.state.final_model = None
        if self.state.ready:
            self.state.log.add("cleaning", config=cfg.to_dict())
        self.current.configure(text=f"Current configuration: {cfg.label()}")
        self.state.emit("config")
        self.app.set_status("Cleaning setup saved. Topics and the final model will use it.")
