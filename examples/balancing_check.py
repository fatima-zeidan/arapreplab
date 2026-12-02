"""Is class weighting the right way to handle imbalanced classes? A comparison with SMOTE and resampling.

AraPrepLab's linear SVM and logistic regression use class weights. This script compares that with no
balancing, SMOTE, random oversampling and random undersampling, on raw text, the same 25 folds, with the
corrected t-test. Every resampler runs inside the training folds only, so test folds are never touched.

    pip install imbalanced-learn
    python examples/balancing_check.py

Results are written to paper/balancing_results.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import make_pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import LinearSVC

from arapreplab.core.stats import corrected_resampled_ttest
from arapreplab.io.console import utf8_output

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "data"
RUNS = [("oclar", "oclar.csv", "review", None), ("twitter", "arabic_twitter.csv", "tweet", None),
        ("arsarcasm_dialectal", "arsarcasm.csv", "tweet", "msa")]


def tfidf():
    # the same word features as AraPrepLab's default
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, token_pattern=r"(?u)\b\w+\b")


METHODS = {
    "no balancing": lambda: make_pipeline(tfidf(), LinearSVC(random_state=42)),
    "class weights (AraPrepLab)": lambda: make_pipeline(tfidf(), LinearSVC(class_weight="balanced", random_state=42)),
    "SMOTE": lambda: make_pipeline(tfidf(), SMOTE(random_state=42), LinearSVC(random_state=42)),
    "random oversampling": lambda: make_pipeline(tfidf(), RandomOverSampler(random_state=42), LinearSVC(random_state=42)),
    "random undersampling": lambda: make_pipeline(tfidf(), RandomUnderSampler(random_state=42),
                                                  LinearSVC(random_state=42)),
}


def main() -> None:
    utf8_output()
    rows = []
    for name, file, col, drop_dialect in RUNS:
        df = pd.read_csv(DATA / file)
        if drop_dialect:
            df = df[df["dialect"] != drop_dialect]
        X, y = df[col].astype(str).values, df["sentiment"].astype(str).values
        folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(X, y))
        scores = {m: np.array([f1_score(y[ts], make().fit(X[tr], y[tr]).predict(X[ts]), average="macro")
                               for tr, ts in folds]) for m, make in METHODS.items()}
        ref = scores["class weights (AraPrepLab)"]
        print(f"{name}: {len(y)} texts")
        for m, s in scores.items():
            t = corrected_resampled_ttest(s - ref, len(folds[0][0]), len(folds[0][1]))
            rows.append({"run": name, "method": m, "macro_f1": round(s.mean(), 4),
                         "vs_class_weights": round(t.mean_diff, 4), "p": round(t.p_value, 3)})
            print(f"  {m:28} {s.mean():.4f}  {t.mean_diff:+.4f}  p = {t.p_value:.3f}")
    out = ROOT / "paper" / "balancing_results.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
