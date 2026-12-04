"""Command line: run the whole analysis without opening the app.

    arapreplab                      start the app
    arapreplab auto data.csv        run Auto analysis on a file and save the results next to it
    arapreplab serve                answer analysis requests from other programs, such as n8n, on this computer

``auto`` prints progress to stderr. The last line on stdout is one JSON object, so another program can read the
result without parsing text. ``serve`` is described in :mod:`arapreplab.server`.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Union

from . import __version__

if TYPE_CHECKING:
    import pandas as pd

    from .core.experiment import Effect

PRESETS = {"quick": (5, 2), "standard": (5, 5), "thorough": (10, 5)}
RESULT_FILES = ("summary.txt", "report.json", "effects.csv", "effects.png", "model.joblib")


def _parser() -> argparse.ArgumentParser:
    """The command-line options."""
    p = argparse.ArgumentParser(prog="arapreplab", description="Test which Arabic cleaning steps help on your data.")
    p.add_argument("--version", action="version", version=f"arapreplab {__version__}")
    sub = p.add_subparsers(dest="command")
    sub.add_parser("gui", help="start the app (the same as running arapreplab with no command)")
    a = sub.add_parser("auto", help="run the whole analysis on a file and save the results")
    a.add_argument("file", help="CSV, TSV or Excel file with a text column and a label column")
    a.add_argument("--text", help="name of the text column (guessed if left out)")
    a.add_argument("--label", help="name of the label column (guessed if left out)")
    a.add_argument("--preset", choices=list(PRESETS), default="standard",
                   help="quick: 5 folds x 2 repeats; standard: 5 x 5 (default); thorough: 10 x 5")
    a.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    a.add_argument("--topics", type=int, default=5, help="number of topics, 0 to skip (default 5)")
    a.add_argument("--dedup", action="store_true", help="drop repeated texts before the analysis")
    a.add_argument("--out", help="folder for the results (default: a folder next to the file)")
    a.add_argument("--quiet", action="store_true", help="no progress messages")
    s = sub.add_parser("serve", help="answer analysis requests from other programs on this computer")
    s.add_argument("--port", type=int, default=8765, help="port to listen on (default 8765)")
    s.add_argument("--host", default="127.0.0.1",
                   help="address to listen on (default 127.0.0.1, this computer only)")
    s.add_argument("--folder", default=str(Path.home() / "arapreplab_runs"),
                   help="where uploaded files, results and the run log are kept "
                        "(default: arapreplab_runs in your home folder)")
    return p


def pick_columns(df: pd.DataFrame, text: Optional[str], label: Optional[str]) -> tuple:
    """Use the columns given, or guess them the same way the app does."""
    from .io.loaders import suggest_label_column, suggest_text_column

    text = text or suggest_text_column(df)
    label = label or suggest_label_column(df, text)
    for name, col in (("text", text), ("label", label)):
        if not col:
            raise ValueError(f"Could not guess the {name} column. Give its name.")
        if col not in df.columns:
            raise ValueError(f"There is no column called '{col}'. The columns are: {', '.join(map(str, df.columns))}.")
    if text == label:
        raise ValueError("The text and label columns must be different.")
    return text, label


def _write_effects(effects: Sequence[Effect], path: Path) -> None:
    """One row per tested choice: how much it changes the score, and the verdict."""
    from .core.auto import step_name

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["choice", "change", "ci_low", "ci_high", "p_holm", "verdict"])
        for e in sorted(effects, key=lambda e: e.mean_diff, reverse=True):
            w.writerow([step_name(e.factor, e.level), f"{e.mean_diff:+.4f}", f"{e.ci_low:+.4f}", f"{e.ci_high:+.4f}",
                        f"{e.p_holm:.4f}", e.verdict])


def _plot_effects(effects: Sequence[Effect], metric: str, path: Path) -> None:
    """The same effects chart as the Results tab, saved as a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .core.auto import METRIC_NAMES, step_name

    rows = sorted(effects, key=lambda e: e.mean_diff)
    colors = {"helps": "#2E8B57", "hurts": "#C0392B"}
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.4), dpi=120)
    y = range(len(rows))
    ax.barh(y, [e.mean_diff for e in rows], color=[colors.get(e.verdict, "#9E9E9E") for e in rows])
    ax.errorbar([e.mean_diff for e in rows], y, xerr=[[e.mean_diff - e.ci_low for e in rows],
                                                     [e.ci_high - e.mean_diff for e in rows]],
                fmt="none", ecolor="black", capsize=3, linewidth=1)
    ax.set_yticks(list(y), [step_name(e.factor, e.level) for e in rows], fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(f"Change in {METRIC_NAMES.get(metric, metric)} when the step is switched on (95% CI)")
    ax.set_title("Green helps, red hurts, grey makes no clear difference", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def analyse_file(path: Union[str, Path], text: Optional[str] = None, label: Optional[str] = None,
                 preset: str = "standard", seed: int = 42, topics: int = 5, out: Optional[Union[str, Path]] = None,
                 progress: Optional[Callable[[int, int, str], None]] = None,
                 dedup: bool = False) -> Dict[str, object]:
    """Load a file, run Auto analysis, save the results in ``out`` and return a short summary as a dict.

    The folder gets summary.txt, report.json (everything), effects.csv, effects.png (the effects chart) and
    model.joblib (the final model, for :meth:`arapreplab.core.final_model.FinalModel.load`). With ``dedup``,
    repeated texts are dropped first (the first copy is kept).
    Raises ValueError with a message meant for people when the file or the columns are not usable.
    """
    from .core.auto import auto_analysis
    from .core.experiment import ExperimentSettings
    from .core.seed import set_global_seed
    from .io.loaders import load_table
    from .io.reports import environment_info, write_json

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Use one of: {', '.join(PRESETS)}.")
    df = load_table(path)
    if df.empty:
        raise ValueError("The file has no rows.")
    text, label = pick_columns(df, text, label)
    df = df.dropna(subset=[text, label])
    if dedup:
        df = df.drop_duplicates(subset=[text])
    if df.empty:
        raise ValueError(f"No row has both a text in '{text}' and a label in '{label}'.")
    out = Path(out) if out else path.with_name(f"{path.stem}_arapreplab")
    out.mkdir(parents=True, exist_ok=True)

    n_splits, n_repeats = PRESETS[preset]
    set_global_seed(seed)
    settings = ExperimentSettings(n_splits=n_splits, n_repeats=n_repeats, seed=seed)
    rep = auto_analysis(df[text].astype(str).tolist(), df[label].astype(str).tolist(), settings,
                        n_topics=topics, progress=progress)

    (out / "summary.txt").write_text(rep.text() + "\n", encoding="utf-8")
    report = rep.to_dict()
    report["data"] = {"file": path.name, "text_column": text, "label_column": label, "rows_used": len(df),
                      "preset": preset, "seed": seed}
    report["environment"] = environment_info()
    write_json(report, out / "report.json")
    _write_effects(rep.result.effects, out / "effects.csv")
    _plot_effects(rep.result.effects, settings.metric, out / "effects.png")
    rep.model.save(out / "model.joblib")

    return {
        "ok": True,
        "file": path.name,
        "texts": rep.audit.n_rows,
        "classes": rep.audit.class_counts,
        "text_column": text,
        "label_column": label,
        "preset": preset,
        "recommended": rep.config.label(),
        "reason": rep.reason,
        "macro_f1": round(rep.check.scores["f1_macro"], 4),
        "accuracy": round(rep.check.scores["accuracy"], 4),
        "majority_macro_f1": round(rep.result.dummy["f1_macro"], 4),
        "clearly_helps": [e.level if e.factor == "stemmer" else e.factor for e in rep.result.effects
                          if e.verdict == "helps"],
        "minutes": round(rep.runtime_s / 60, 2),
        "out": str(out.resolve()),
        "files": {name: str((out / name).resolve()) for name in RESULT_FILES},
        "summary": rep.summary,
    }


def _auto(args: argparse.Namespace) -> int:
    """``arapreplab auto``: one file, results in a folder, one JSON line on stdout."""
    from .io.console import utf8_output

    utf8_output()

    def progress(done: int, total: int, message: str) -> None:
        """Print progress to stderr, so stdout stays clean for the JSON line."""
        if not args.quiet:
            print(f"[{done:3d}%] {message}", file=sys.stderr, flush=True)

    try:
        result = analyse_file(args.file, args.text, args.label, args.preset, args.seed, args.topics, args.out,
                              progress, dedup=args.dedup)
    except Exception as exc:  # any failure becomes one readable line, for people and for other programs
        message = str(exc).split("\n")[0] or type(exc).__name__
        print(f"Error: {message}", file=sys.stderr)
        print(json.dumps({"ok": False, "error": message}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Start the app, or run a command. Returns the exit code."""
    args = _parser().parse_args(argv)
    if args.command == "auto":
        return _auto(args)
    if args.command == "serve":
        from .server import serve

        serve(args.host, args.port, args.folder)
        return 0
    from .gui.app import run

    run()
    return 0
