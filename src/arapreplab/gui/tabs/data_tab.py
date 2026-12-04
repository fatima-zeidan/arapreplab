"""Tab 1: load a file, choose columns, audit the data."""
from __future__ import annotations

from importlib import resources
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import TYPE_CHECKING

import customtkinter as ctk

from ...core.audit import audit_dataset
from ...io.loaders import load_table, suggest_label_column, suggest_text_column
from ..rtl import plot_text, set_textbox
from ..widgets import FONT, PRIMARY, SECONDARY, PlotFrame, header, hint, tip

if TYPE_CHECKING:
    from ..app import AraPrepLabApp


class DataTab:
    def __init__(self, parent: ctk.CTkFrame, app: AraPrepLabApp) -> None:
        self.app = app
        self.state = app.appstate
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_columnconfigure(1, weight=1)
        parent.grid_rowconfigure(3, weight=1)

        header(parent, "1. Load your Arabic data").grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 0))
        hint(parent, "CSV, TSV or Excel file with one column of Arabic text and one column of labels "
                     "(e.g. positive / negative).").grid(row=1, column=0, columnspan=2, sticky="w", padx=12)

        bars = ctk.CTkFrame(parent, fg_color="transparent")
        bars.grid(row=2, column=0, columnspan=2, sticky="ew", padx=12, pady=8)
        bar = ctk.CTkFrame(bars, fg_color="transparent")  # first row: the file
        bar.pack(fill="x")
        cols = ctk.CTkFrame(bars, fg_color="transparent")  # second row: the columns, so both fit at any text size
        cols.pack(fill="x", pady=(6, 0))
        tip(ctk.CTkButton(bar, text="Open file…", fg_color=PRIMARY, command=self.open_file),
            "CSV, TSV, TXT or Excel. UTF-8 and Windows Arabic (cp1256) files both work.").pack(side="left")
        tip(ctk.CTkButton(bar, text="Load sample data", fg_color=SECONDARY, command=self.load_sample),
            "600 short made-up restaurant reviews, to try the app without your own data.").pack(side="left", padx=8)
        self.file_label = ctk.CTkLabel(bar, text="No file loaded", font=FONT)
        self.file_label.pack(side="left", padx=8)

        ctk.CTkLabel(cols, text="Text column:").pack(side="left", padx=(0, 4))
        self.text_var = ctk.StringVar(value="")
        self.text_menu = ctk.CTkOptionMenu(cols, variable=self.text_var, values=[""], width=170)
        self.text_menu.pack(side="left")
        ctk.CTkLabel(cols, text="Label column:").pack(side="left", padx=(16, 4))
        self.label_var = ctk.StringVar(value="")
        self.label_menu = ctk.CTkOptionMenu(cols, variable=self.label_var, values=[""], width=170)
        self.label_menu.pack(side="left")
        tip(ctk.CTkButton(cols, text="Use columns & audit", command=self.apply_columns),
            "Press this after changing a column. The guesses are made when the file opens.").pack(side="left", padx=12)
        self.dedup_var = ctk.BooleanVar(value=False)
        tip(ctk.CTkCheckBox(cols, text="Drop repeated texts", variable=self.dedup_var, command=self.apply_columns),
            "Keeps only the first copy of each text. Copies of the same text in both the training and the test "
            "part make scores look better than they are. The audit below says how many there are.").pack(
            side="left", padx=4)

        left = ctk.CTkFrame(parent)
        left.grid(row=3, column=0, sticky="nsew", padx=(12, 6), pady=(0, 12))
        left.grid_rowconfigure(1, weight=1)
        left.grid_rowconfigure(3, weight=1)
        left.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(left, text="Preview (first rows)", font=FONT).grid(row=0, column=0, sticky="w", padx=8, pady=4)
        self.preview = ctk.CTkTextbox(left, font=FONT, wrap="word")
        self.preview.grid(row=1, column=0, sticky="nsew", padx=8)
        ctk.CTkLabel(left, text="Data audit", font=FONT).grid(row=2, column=0, sticky="w", padx=8, pady=4)
        self.audit_box = ctk.CTkTextbox(left, font=FONT, wrap="word")
        self.audit_box.grid(row=3, column=0, sticky="nsew", padx=8, pady=(0, 8))

        self.plot = PlotFrame(parent, width=5, height=3.4)
        self.plot.grid(row=3, column=1, sticky="nsew", padx=(6, 12), pady=(0, 12))
        set_textbox(self.preview, "Nothing loaded yet.\n\nPress Open file… to choose your data, or Load sample "
                                  "data to try the app first.", rtl=False)
        self.plot.placeholder("The number of texts per class\nwill show here.")

    def open_file(self) -> None:
        """Ask for a data file and load it."""
        path = filedialog.askopenfilename(
            title="Open data file",
            filetypes=[("Data files", "*.csv *.tsv *.txt *.xlsx *.xls"), ("All files", "*.*")])
        if path:
            self.load(path)

    def load_sample(self) -> None:
        """Load the synthetic sample dataset that ships with the package."""
        ref = resources.files("arapreplab").joinpath("data/sample_reviews.csv")
        with resources.as_file(ref) as p:
            self.load(str(p))

    def load(self, path: str) -> None:
        """Read a data file, guess the text and label columns, and run the audit."""
        try:
            df = load_table(path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Could not open file", str(exc))
            return
        if df.empty:
            messagebox.showerror("Empty file", "The file has no rows.")
            return
        self.state.df = df
        self.state.data_path = path
        self.state.result = None
        cols = [str(c) for c in df.columns]
        self.text_menu.configure(values=cols)
        self.label_menu.configure(values=cols)
        t = suggest_text_column(df) or cols[0]
        lab = suggest_label_column(df, t) or cols[-1]
        self.text_var.set(t)
        self.label_var.set(lab)
        self.file_label.configure(text=f"{Path(path).name}  ({len(df)} rows, one text per row)")
        self.apply_columns()

    def apply_columns(self) -> None:
        """Check the chosen columns, then audit the data and tell the other tabs."""
        if self.state.df is None:
            messagebox.showinfo("No data", "Open a file first.")
            return
        t, lab = self.text_var.get(), self.label_var.get()
        if t == lab:
            messagebox.showerror("Columns", "Text and label columns must be different.")
            return
        n_classes = self.state.df[lab].nunique(dropna=True)
        if n_classes < 2:
            messagebox.showerror("Labels", f"Column '{lab}' has fewer than two classes.")
            return
        if n_classes > 50:
            if not messagebox.askyesno("Labels", f"'{lab}' has {n_classes} distinct values. Use it as labels anyway?"):
                return
        usable = self.state.df.dropna(subset=[t, lab])
        if usable.empty:
            messagebox.showerror("No usable rows", f"No row has both a text in '{t}' and a label in '{lab}'. "
                                                   "Check that you picked the right columns.")
            return
        self.state.text_column, self.state.label_column = t, lab
        self.state.drop_duplicates = bool(self.dedup_var.get())
        self.state.forget_results()
        self.state.audit = audit_dataset(self.state.texts(), self.state.labels())
        self.state.log.start(self.state.data_path, t, lab, self.state.config.to_dict(), self.state.drop_duplicates)
        self.refresh()
        self.state.emit("data")
        a = self.state.audit
        note = f"{len(a.warnings)} warning(s) in the audit" if a.warnings else "no warnings in the audit"
        dropped = len(usable) - a.n_rows
        extra = f" ({dropped} repeated texts dropped)" if dropped else ""
        self.app.set_status(f"Loaded {a.n_rows} texts{extra}, {len(a.class_counts)} classes, {note}.")

    def refresh(self) -> None:
        """Redraw this tab from the shared state."""
        st = self.state
        rows = st.clean_frame().head(12)
        lines = [f"[{r[st.label_column]}]  {r[st.text_column]}" for _, r in rows.iterrows()]
        set_textbox(self.preview, "\n".join(lines))
        a = st.audit
        if a is None:
            return
        info = [
            f"Texts (rows): {a.n_rows}    empty: {a.n_empty}    mean length: {a.mean_tokens:.1f} words",
            "Classes: " + ", ".join(f"{k}={v}" for k, v in a.class_counts.items()),
            f"Majority-class accuracy: {a.majority_accuracy:.1%}   (imbalance {a.imbalance_ratio:.1f}:1)",
            f"Exact duplicates: {a.exact_duplicates}    after normalization: {a.normalized_duplicates}    "
            f"with conflicting labels: {a.conflicting_duplicates}",
            f"Arabic-script share: {a.arabic_script_share:.0%}    Arabizi rows: {a.arabizi_rows}    "
            f"Latin-only rows: {a.latin_only_rows}",
            f"Texts with common dialect words: {a.dialect_rows} ({a.dialect_rows / max(a.n_rows, 1):.0%})"
            + (f", most often {'، '.join(str(w) for w, _ in a.dialect_words[:5])}" if a.dialect_words else ""),
            "",
            "Warnings:" if a.warnings else "No warnings.",
        ] + [f"• {w}" for w in a.warnings]
        set_textbox(self.audit_box, "\n".join(info), rtl=False)
        ax = self.plot.new_axes()
        names = list(a.class_counts)
        ax.bar([plot_text(n) for n in names], [a.class_counts[n] for n in names], color="#4C78A8")
        ax.set_title("Documents per class")
        ax.set_ylabel("count")
        self.plot.draw()
