"""Check negation marking on short sentences we wrote by hand.

Run from the repository root:
    python examples/negation_check.py

Trains the best cleaning found for the UCI tweets, with and without negation
marking, on each dataset, and counts how many of the sentences below get the
right label. The cross-validated macro-F1 is printed as well, so a gain on these
sentences can be compared with the effect on the whole dataset.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from arapreplab.core import PreprocessConfig
from arapreplab.core.models import build_pipeline
from arapreplab.core.normalize import STEP_ORDER
from arapreplab.io.console import utf8_output

DATA = Path(__file__).parent / "data"

SENTENCES = {
    "ما بنصح فيه أبداً": "negative",
    "الأكل مش طيب": "negative",
    "ما عجبني المكان": "negative",
    "الخدمة مش منيحة أبداً": "negative",
    "لا أنصح به": "negative",
    "لم يعجبني أبدا": "negative",
    "هاد القرار ظالم ومرفوض": "negative",
    "الأكل مش طيب بس الخدمة حلوة": "positive",
    "الأكل كتير طيب والخدمة ممتازة": "positive",
    "الخدمة كانت ممتازة والاكل طيب": "positive",
}


def main() -> None:
    utf8_output()
    steps = tuple(k for k in STEP_ORDER if k != "remove_digits")
    datasets = {
        "UCI tweets": pd.read_csv(DATA / "arabic_twitter.csv", keep_default_na=False).rename(columns={"tweet": "text"}),
        "OCLAR": pd.read_csv(DATA / "oclar.csv", keep_default_na=False).rename(columns={"review": "text"}),
    }
    for negation in (False, True):
        cfg = PreprocessConfig(steps=steps, stopwords=True, stemmer="isri", negation=negation)
        for name, df in datasets.items():
            X = np.asarray(cfg.transform(df["text"]), dtype=object)
            y = df["sentiment"].to_numpy()
            cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
            f1 = cross_val_score(build_pipeline("svm", "word_1_2", 42), X, y, cv=cv, scoring="f1_macro").mean()
            model = build_pipeline("svm", "word_1_2", 42).fit(X, y)
            preds = model.predict(np.asarray(cfg.transform(SENTENCES), dtype=object))
            right = sum(p == gold for p, gold in zip(preds, SENTENCES.values()))
            label = "with negation marking   " if negation else "without negation marking"
            print(f"{label}  {name:10s}  macro-F1 {f1:.4f}  sentences right {right}/{len(SENTENCES)}")


if __name__ == "__main__":
    main()
