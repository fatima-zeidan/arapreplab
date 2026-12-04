"""Tab 4: effects of each step, best configuration, ranking."""
from __future__ import annotations

from tkinter import messagebox
from typing import TYPE_CHECKING, Optional

import customtkinter as ctk

from ...core.auto import METRIC_NAMES
from ...core.normalize import STEPS
from ...core.stemming import STEMMER_LABELS
from ..rtl import set_textbox
from ..widgets import BAD, GOOD, MUTED, NEUTRAL, PRIMARY, PlotFrame, header, tip

if TYPE_CHECKING:
    from ...core.experiment import ExperimentResult
    from ..app import AraPrepLabApp

COLORS = {"helps": "#4C9F70", "hurts": "#C8553D", "no clear effect": "#9A9A9A"}


def effect_name(factor: str, level: str) -> str:
    """Readable name for an effect row."""
    if factor == "stemmer":
        return STEMMER_LABELS.get(level, level)
    if factor in STEPS:
        return STEPS[factor].label_en
    return {"remove_stopwords": "Remove stopwords", "mark_negation": "Mark negation"}.get(factor, factor)


class ResultsTab:
    def __init__(self, parent: ctk.CTkFrame, app: AraPrepLabApp) -> None:
        self.app = app
        self.state = app.appstate
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(2, weight=1)
        header(parent, "4. Results").grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(10, 0))
        self.short = ctk.CTkFrame(parent, corner_radius=10)
        self.short.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12, pady=6)
        self.short.grid_columnconfigure(0, weight=1)
        self._line("Run an experiment first (tab 3). The results will show here.", NEUTRAL, bold=False)
        # the chart, the table and the ranking each get a tab, so the chart keeps its room at any text size
        views = ctk.CTkTabview(parent, height=300)
        views.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=12, pady=(0, 4))
        chart_tab = views.add("Effects chart")
        table_tab = views.add("Effects table")
        top_tab = views.add("Top setups")
        for tab in (chart_tab, table_tab, top_tab):
            tab.grid_columnconfigure(0, weight=1)
            tab.grid_rowconfigure(0, weight=1)
        self.views = views
        self.plot = PlotFrame(chart_tab, width=9, height=4)
        self.plot.grid(row=0, column=0, sticky="nsew")
        self.plot.placeholder("The effect of each step will show here.")
        self.effects_box = ctk.CTkTextbox(table_tab, font=("Consolas", 12), wrap="none")
        self.effects_box.grid(row=0, column=0, sticky="nsew")
        self.table = ctk.CTkTextbox(top_tab, font=("Consolas", 12), wrap="none")
        self.table.grid(row=0, column=0, sticky="nsew")
        tip(ctk.CTkButton(parent, text="Use best configuration", fg_color=PRIMARY, command=self.use_best),
            "Copies the best setup to tab 2, so topics, the final model and the BERT check use it.").grid(
            row=3, column=0, sticky="w", padx=12, pady=(0, 10))
        app.appstate.subscribe("result", self.refresh)
        app.appstate.subscribe("data", self.clear)

    def _line(self, text: str, color: Optional[str] = None, bold: bool = True, small: bool = False) -> None:
        """Add one line to the In short panel."""
        font = ("Arial", 12) if small else ("Arial", 15, "bold") if bold else ("Arial", 14)
        ctk.CTkLabel(self.short, text=text, font=font, anchor="w", justify="left", wraplength=1150,
                     text_color=color or ("gray10", "gray90")).grid(sticky="ew", padx=12,
                                                                    pady=(6 if not self.short.winfo_children() else 0, 2))

    def _short_summary(self, r: ExperimentResult) -> None:
        """Plain-language summary: what helped, what hurt, the planned test, the best setup."""
        for w in self.short.winfo_children():
            w.destroy()
        m = r.settings.metric
        mname = METRIC_NAMES.get(m, m)
        helps = [e for e in r.effects if e.verdict == "helps"]
        hurts = [e for e in r.effects if e.verdict == "hurts"]
        self._line("In short", bold=True)
        for e in helps:
            self._line(f"✓ Clearly helps: {effect_name(e.factor, e.level)} ({e.mean_diff:+.3f} {mname})", GOOD)
        for e in hurts:
            self._line(f"✗ Clearly hurts: {effect_name(e.factor, e.level)} ({e.mean_diff:+.3f} {mname})", BAD)
        others = len(r.effects) - len(helps) - len(hurts)
        if helps or hurts:
            self._line(f"The other {others} choices make no clear difference on this data.", NEUTRAL, bold=False)
        else:
            self._line("No single step makes a clear difference on this data.", NEUTRAL)
        fvb = r.full_vs_baseline
        if fvb:
            clear = fvb["p_value"] < r.settings.alpha
            word = "a clear difference" if clear else "not a clear difference"
            self._line(f"All tested steps together vs raw text: {fvb['mean_diff']:+.3f} (95% CI {fvb['ci_low']:+.3f} "
                       f"to {fvb['ci_high']:+.3f}, p = {fvb['p_value']:.3f}), {word}. This is the planned test.",
                       GOOD if clear and fvb["mean_diff"] > 0 else None, bold=False)
        bvb = r.best_vs_baseline
        self._line(f"Best setup: {r.best.config.label()}  ({mname} = {r.best.mean(m):.3f} ± {r.best.std(m):.3f}). "
                   f"Raw text: {r.baseline.mean(m):.3f}. Always guessing the largest class: {r.dummy[m]:.3f}. "
                   f"The best setup was picked from {bvb.get('selected_from', len(r.scores))} setups, so its gap of "
                   f"{bvb['mean_diff']:+.3f} over raw text is optimistic.", small=True)
        self._line("How to read p: below 0.05 means the difference is unlikely to be luck. Green bars passed that "
                   "test even after correcting for testing many steps at once.", MUTED, small=True)
        for w in r.warnings:
            self._line(f"Warning: {w}", BAD, small=True)

    def clear(self) -> None:
        """Empty the tab when new data is loaded."""
        for w in self.short.winfo_children():
            w.destroy()
        self._line("Run an experiment first (tab 3). The results will show here.", NEUTRAL, bold=False)
        self.plot.placeholder("The effect of each step will show here.")
        set_textbox(self.table, "", rtl=False)
        set_textbox(self.effects_box, "", rtl=False)

    def refresh(self) -> None:
        """Redraw this tab from the shared state."""
        r = self.state.result
        if r is None:
            return
        self._short_summary(r)
        m = r.settings.metric

        effects = list(reversed(r.effects))
        ax = self.plot.new_axes()
        names = [effect_name(e.factor, e.level) for e in effects]
        means = [e.mean_diff for e in effects]
        errs = [[e.mean_diff - e.ci_low for e in effects], [e.ci_high - e.mean_diff for e in effects]]
        ax.barh(names, means, xerr=errs, color=[COLORS[e.verdict] for e in effects], capsize=3)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel(f"Change in {METRIC_NAMES.get(m, m)} when the step is switched on (95% CI)")
        ax.set_title("Effect of each preprocessing choice")
        ax.tick_params(axis="y", labelsize=9)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=c, label=k) for k, c in COLORS.items()], loc="lower right", fontsize=8)
        self.plot.draw()

        rows = [f"{'#':>2}  {m:>8}  {'±sd':>6}  configuration"]
        for i, s in enumerate(r.ranked()[:25], 1):
            rows.append(f"{i:>2}  {s.mean(m):8.3f}  {s.std(m):6.3f}  {s.config.label()}")
        set_textbox(self.table, "\n".join(rows), rtl=False)

        er = [f"{'choice':32} {'effect':>8} {'95% CI':>19} {'p':>7} {'p(Holm)':>8} {'pairs':>5}  verdict"]
        for e in r.effects:
            er.append(f"{effect_name(e.factor, e.level):32} {e.mean_diff:+8.4f} [{e.ci_low:+.4f},{e.ci_high:+.4f}] "
                      f"{e.p_value:7.3f} {e.p_holm:8.3f} {e.n_pairs:5d}  {e.verdict}")
        set_textbox(self.effects_box, "\n".join(er), rtl=False)

    def use_best(self) -> None:
        """Copy the best configuration into the Cleaning tab."""
        r = self.state.result
        if r is None:
            messagebox.showinfo("No results", "Run an experiment first.")
            return
        self.state.config = r.best.config
        self.state.final_model = None
        self.state.log.add("use_best", config=r.best.config.to_dict())
        self.app.cleaning.show_config(r.best.config)
        self.state.emit("config")
        self.app.set_status("Best setup copied to tab 2. Topics, the final model and the BERT check now use it.")
