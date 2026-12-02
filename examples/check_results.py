"""Independent checks of the numbers AraPrepLab reports.

Run from the repository root:
    python examples/check_results.py

1. Dataset counts match the numbers published by the dataset authors.
2. The raw-text scores are recomputed with plain scikit-learn, without the
   experiment engine, and must match the engine to 4 decimal places.
3. Labels are shuffled at random. Real cleaning cannot help on random labels,
   so the tool must report chance-level scores and no step that "helps".
   If it did, information would be leaking between training and test folds.
4. The corrected t-test is redone by hand from the saved fold scores.

Takes about a minute.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import LinearSVC

from arapreplab.core import ExperimentSettings, run_experiment
from arapreplab.io.console import utf8_output

DATA = Path(__file__).parent / "data"
failures = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        failures.append(name)


def plain_sklearn_raw_score(texts, labels, seed=42, folds=5, repeats=5) -> float:
    """Raw text, word 1-2-gram TF-IDF, linear SVM, written without any AraPrepLab code."""
    X = np.asarray(texts, dtype=object)
    y = np.asarray(labels)
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    scores = []
    for tr, te in cv.split(np.zeros(len(y)), y):
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                              token_pattern=r"(?u)\b\w+\b")
        clf = LinearSVC(class_weight="balanced", random_state=seed)
        clf.fit(vec.fit_transform(X[tr]), y[tr])
        scores.append(f1_score(y[te], clf.predict(vec.transform(X[te])), average="macro"))
    return float(np.mean(scores))


def main() -> None:
    utf8_output()
    oclar = pd.read_csv(DATA / "oclar.csv", keep_default_na=False)
    tw = pd.read_csv(DATA / "arabic_twitter.csv", keep_default_na=False)
    sarc = pd.read_csv(DATA / "arsarcasm.csv", keep_default_na=False)

    print("1. Dataset counts")
    stars = oclar["rating"].value_counts().sort_index().to_dict()
    check("OCLAR rows and stars", len(oclar) == 3916 and stars == {1: 303, 2: 148, 3: 418, 4: 734, 5: 2313},
          f"{len(oclar)} rows, {stars}")
    check("Twitter rows", len(tw) == 1995 and tw["sentiment"].value_counts().to_dict() ==
          {"positive": 1000, "negative": 995}, f"{len(tw)} rows (2000 minus 5 empty files)")
    check("ArSarcasm rows", len(sarc) == 10547 and (sarc["sarcasm"] == "sarcastic").sum() == 1682,
          f"{len(sarc)} rows, {(sarc['sarcasm'] == 'sarcastic').sum()} sarcastic")

    print("\n2. Raw-text scores, engine vs plain scikit-learn")
    s = ExperimentSettings(factors=("normalize_alef",), stemmers=("none",), n_splits=5, n_repeats=5, seed=42)
    for name, df, col in [("OCLAR", oclar, "review"), ("Twitter", tw, "tweet")]:
        engine = run_experiment(df[col], df["sentiment"], s).baseline.mean("f1_macro")
        plain = plain_sklearn_raw_score(df[col].tolist(), df["sentiment"].tolist())
        check(f"{name} raw macro-F1", abs(engine - plain) < 1e-4, f"engine {engine:.4f}, plain {plain:.4f}")

    print("\n3. Shuffled labels (nothing should help)")
    rng = np.random.default_rng(0)
    shuffled = rng.permutation(tw["sentiment"].to_numpy())
    s = ExperimentSettings(factors=("normalize_alef", "remove_diacritics", "remove_punctuation", "remove_stopwords"),
                           stemmers=("none", "light", "isri"), n_splits=5, n_repeats=3, seed=42)
    r = run_experiment(tw["tweet"], shuffled, s)
    best = r.best.mean("f1_macro")
    helps = [e.factor for e in r.effects if e.verdict != "no clear effect"]
    check("scores at chance level", 0.40 < best < 0.56, f"best macro-F1 {best:.3f} (chance is about 0.50)")
    check("no step flagged", not helps, f"flagged: {helps or 'none'}")

    print("\n4. Corrected t-test by hand")
    s = ExperimentSettings(factors=("normalize_alef",), stemmers=("none", "isri"), n_splits=5, n_repeats=5, seed=42)
    r = run_experiment(tw["tweet"], tw["sentiment"], s)
    a = np.asarray(r.best.fold_scores["f1_macro"])
    b = np.asarray(r.baseline.fold_scores["f1_macro"])
    d = a - b
    n = len(d)
    n_test = len(tw) // 5
    n_train = len(tw) - n_test
    t = d.mean() / np.sqrt((1 / n + n_test / n_train) * d.var(ddof=1))
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    engine_p = r.best_vs_baseline["p_value"]
    check("p-value", abs(p - engine_p) < 1e-3, f"by hand {p:.5f}, engine {engine_p:.5f}")

    print("\nAll checks passed." if not failures else f"\nFailed: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
