"""Reproduce every number reported in the paper.

Run from the repository root after preparing the data (see examples/prepare_datasets.py):

    python examples/reproduce_paper.py            # all runs, about 30 to 60 minutes on a laptop
    python examples/reproduce_paper.py --only oclar twitter

Each run writes its own folder under results/, and a summary table is written to
results/paper_results.csv and results/paper_results.md.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from case_study import run_case  # noqa: E402
from arapreplab.io.console import utf8_output

DATA = Path(__file__).parent / "data"

RUNS = {
    "oclar": dict(data=DATA / "oclar.csv", text_column="review", label_column="sentiment"),
    "oclar_dedup": dict(data=DATA / "oclar.csv", text_column="review", label_column="sentiment", dedup=True),
    "twitter": dict(data=DATA / "arabic_twitter.csv", text_column="tweet", label_column="sentiment"),
    "arsarcasm_dialectal": dict(data=DATA / "arsarcasm.csv", text_column="tweet", label_column="sentiment",
                                where="dialect!=msa"),
    "oclar_char": dict(data=DATA / "oclar.csv", text_column="review", label_column="sentiment",
                       features="char_2_5"),
    "twitter_char": dict(data=DATA / "arabic_twitter.csv", text_column="tweet", label_column="sentiment",
                         features="char_2_5"),
}


def main() -> None:
    utf8_output()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="*", choices=list(RUNS), help="run only these")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    rows = []
    for name in args.only or list(RUNS):
        cfg = dict(RUNS[name])
        cfg["data"] = str(cfg["data"])
        t0 = time.time()
        r = run_case(name=name, repeats=args.repeats, **cfg)
        m = r.settings.metric
        full = r.full_vs_baseline or {}
        helps = [f"{e.factor}{'' if e.level == 'on' else ' ' + e.level}" for e in r.effects if e.verdict == "helps"]
        hurts = [f"{e.factor}{'' if e.level == 'on' else ' ' + e.level}" for e in r.effects if e.verdict == "hurts"]
        rows.append({
            "run": name, "docs": r.n_docs, "classes": len(r.class_counts), "features": r.settings.features,
            "majority": round(r.dummy[m], 4), "raw": round(r.baseline.mean(m), 4),
            "all_steps": round(r.baseline.mean(m) + full.get("mean_diff", float("nan")), 4),
            "all_vs_raw": round(full.get("mean_diff", float("nan")), 4),
            "all_vs_raw_p": round(full.get("p_value", float("nan")), 4),
            "best": round(r.best.mean(m), 4), "best_config": r.best.config.label(),
            "helps": "; ".join(helps) or "-", "hurts": "; ".join(hurts) or "-",
            "minutes": round((time.time() - t0) / 60, 1),
        })
        print(f"{name} done in {rows[-1]['minutes']} min")

    out = Path("results")
    out.mkdir(exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "paper_results.csv", index=False)
    header = "| " + " | ".join(table.columns) + " |\n|" + "---|" * len(table.columns) + "\n"
    body = "".join("| " + " | ".join(str(v) for v in row) + " |\n" for row in table.itertuples(index=False))
    (out / "paper_results.md").write_text(header + body, encoding="utf-8")
    print(table.drop(columns=["best_config"]).to_string(index=False))


if __name__ == "__main__":
    main()
