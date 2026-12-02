"""Compare the best TF-IDF setup with Arabic BERT models on the paper's datasets.

Run reproduce_paper.py first, so the best setup of each run can be read from results/. Then:

    pip install -e ".[bert]"
    python examples/bert_compare.py                       # CAMeLBERT-Mix on the three word-feature runs
    python examples/bert_compare.py --models camelbert_mix arabert marbert

Each model is downloaded once (about 500 MB). On a laptop CPU each dataset takes a few minutes per model.
The table is written to paper/bert_results.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from arapreplab.core import ExperimentSettings, PreprocessConfig, set_global_seed
from arapreplab.core.transformer import TRANSFORMERS, compare_with_transformer
from arapreplab.io import load_table

sys.path.insert(0, str(Path(__file__).parent))
from case_study import filter_rows  # noqa: E402
from reproduce_paper import RUNS  # noqa: E402
from arapreplab.io.console import utf8_output

ROOT = Path(__file__).resolve().parents[1]


def best_config(run: str) -> PreprocessConfig:
    """The best setup found by reproduce_paper.py, or raw text if that run has not been done."""
    report = ROOT / "results" / run / "report.json"
    if not report.exists():
        print(f"  {report} not found, so TF-IDF uses raw text. Run examples/reproduce_paper.py first.")
        return PreprocessConfig()
    return PreprocessConfig.from_dict(json.loads(report.read_text(encoding="utf-8"))["experiment"]["best"]["config"])


def load(run: str):
    """The same rows as reproduce_paper.py uses for this run."""
    cfg = RUNS[run]
    df = load_table(cfg["data"]).dropna(subset=[cfg["text_column"], cfg["label_column"]])
    df = filter_rows(df, cfg.get("where"))
    if cfg.get("dedup"):
        df = df.drop_duplicates(subset=[cfg["text_column"]])
    return df[cfg["text_column"]].astype(str).tolist(), df[cfg["label_column"]].astype(str).tolist()


def main() -> None:
    utf8_output()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="*", default=["camelbert_mix"], help=f"any of {list(TRANSFORMERS)}")
    ap.add_argument("--runs", nargs="*", default=["oclar", "twitter", "arsarcasm_dialectal"])
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    rows = []
    for run in args.runs:
        texts, labels = load(run)
        cfg = best_config(run)
        for model in args.models:
            print(f"{run}: {model} on {len(texts)} texts", flush=True)
            set_global_seed(42)
            t0 = time.time()
            r = compare_with_transformer(texts, labels, model, cfg, ExperimentSettings(n_repeats=args.repeats, seed=42))
            rows.append({"run": run, "model": r.model, "docs": r.n_docs, "tfidf": round(r.mean("tfidf"), 4),
                         "bert": round(r.mean("bert"), 4), "bert_minus_tfidf": round(r.test["mean_diff"], 4),
                         "p": round(r.test["p_value"], 4), "verdict": r.verdict,
                         "minutes": round((time.time() - t0) / 60, 1), "tfidf_setup": r.tfidf_label})
            print(f"  TF-IDF {r.mean('tfidf'):.4f}  BERT {r.mean('bert'):.4f}  p = {r.test['p_value']:.4f}  "
                  f"{r.verdict}", flush=True)
    out = ROOT / "paper" / "bert_results.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
