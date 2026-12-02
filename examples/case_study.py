"""Run one case study from the command line (no GUI).

Examples:
    python examples/case_study.py examples/data/oclar.csv review sentiment
    python examples/case_study.py examples/data/oclar.csv review sentiment --dedup
    python examples/case_study.py examples/data/arsarcasm.csv tweet sentiment --where "dialect!=msa"
    python examples/case_study.py examples/data/arabic_twitter.csv tweet sentiment --features char_2_5

Results go to results/<name>/: report.json, effects.csv, ranking.csv, effects.png, audit.json, capsule/.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from arapreplab.core import ExperimentSettings, audit_dataset, run_experiment, set_global_seed  # noqa: E402
from arapreplab.core.experiment import ExperimentResult  # noqa: E402
from arapreplab.io import build_report, load_table, write_capsule, write_json  # noqa: E402
from arapreplab.io.console import utf8_output

COLORS = {"helps": "#4C9F70", "hurts": "#C8553D", "no clear effect": "#9A9A9A"}


def filter_rows(df: pd.DataFrame, where: Optional[str]) -> pd.DataFrame:
    """Keep rows matching 'column=value' or 'column!=value'."""
    if not where:
        return df
    if "!=" in where:
        col, val = where.split("!=", 1)
        return df[df[col.strip()].astype(str) != val.strip()]
    col, val = where.split("=", 1)
    return df[df[col.strip()].astype(str) == val.strip()]


def run_case(data: str, text_column: str, label_column: str, name: Optional[str] = None,
             design: str = "screening", model: str = "svm", features: str = "word_1_2", folds: int = 5,
             repeats: int = 5, seed: int = 42, dedup: bool = False, where: Optional[str] = None,
             out_root: str = "results", quiet: bool = False) -> ExperimentResult:
    set_global_seed(seed)
    df = load_table(data).dropna(subset=[text_column, label_column])
    df = filter_rows(df, where)
    if dedup:
        df = df.drop_duplicates(subset=[text_column])
    texts = df[text_column].astype(str).tolist()
    labels = df[label_column].astype(str).tolist()
    name = name or Path(data).stem
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)

    audit = audit_dataset(texts, labels)
    write_json(audit.to_dict(), out / "audit.json")

    settings = ExperimentSettings(design=design, model=model, features=features, n_splits=folds,
                                  n_repeats=repeats, seed=seed)
    progress = None if quiet else (lambda d, t, m: print(f"\r{name}: {d}/{t} fits", end="", flush=True))
    result = run_experiment(texts, labels, settings, progress=progress)
    if not quiet:
        print()

    info = {"file": Path(data).name, "text_column": text_column, "label_column": label_column,
            "filter": where, "deduplicated": dedup, "rows_used": len(texts)}
    write_json(build_report(result, info, audit.to_dict()), out / "report.json")
    pd.DataFrame([e.to_dict() for e in result.effects]).to_csv(out / "effects.csv", index=False)
    pd.DataFrame([{"config": s.config.label(), "f1_macro": s.mean("f1_macro"), "sd": s.std("f1_macro"),
                   "accuracy": s.mean("accuracy")} for s in result.ranked()]).to_csv(out / "ranking.csv",
                                                                                      index=False)
    write_capsule(out / "capsule", settings)
    plot_effects(result, out / "effects.png", title=name)
    return result


def plot_effects(result: ExperimentResult, path: Path, title: str = "") -> None:
    eff = list(reversed(result.effects))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([f"{e.factor} ({e.level})" if e.factor == "stemmer" else e.factor for e in eff],
            [e.mean_diff for e in eff],
            xerr=[[e.mean_diff - e.ci_low for e in eff], [e.ci_high - e.mean_diff for e in eff]],
            color=[COLORS[e.verdict] for e in eff], capsize=3)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(f"Change in {result.settings.metric} when the step is on (95% CI)")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    utf8_output()
    ap = argparse.ArgumentParser(description="Run one AraPrepLab case study.")
    ap.add_argument("data")
    ap.add_argument("text_column")
    ap.add_argument("label_column")
    ap.add_argument("--name")
    ap.add_argument("--design", default="screening", choices=["screening", "factorial"])
    ap.add_argument("--model", default="svm")
    ap.add_argument("--features", default="word_1_2")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dedup", action="store_true", help="drop repeated texts before the experiment")
    ap.add_argument("--where", help="row filter such as dialect=egypt or dialect!=msa")
    args = ap.parse_args()

    r = run_case(args.data, args.text_column, args.label_column, args.name, args.design, args.model,
                 args.features, args.folds, args.repeats, args.seed, args.dedup, args.where)
    m = r.settings.metric
    print(f"Raw text: {r.baseline.mean(m):.4f}   best: {r.best.mean(m):.4f} ({r.best.config.label()})")
    if r.full_vs_baseline:
        f = r.full_vs_baseline
        print(f"All steps vs raw: {f['mean_diff']:+.4f} [{f['ci_low']:+.4f}, {f['ci_high']:+.4f}] p={f['p_value']:.4f}")
    print(f"Majority-class baseline: {r.dummy[m]:.4f}")
    for e in r.effects:
        print(f"  {e.factor:30s} {e.level:6s} {e.mean_diff:+.4f}  p_holm={e.p_holm:.4f}  {e.verdict}")


if __name__ == "__main__":
    main()
