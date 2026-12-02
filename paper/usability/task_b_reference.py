# Task B reference solution: the same questions as task A, in plain Python without AraPrepLab.
# Used to time how long it takes to type and run a ready-made solution (a lower bound for writing it).
import re

import numpy as np
import pandas as pd
from nltk.stem.isri import ISRIStemmer
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

# 1. count the tweets and the negative ones
df = pd.read_csv("examples/data/arabic_twitter.csv")
print("tweets:", len(df))
print("negative:", (df["sentiment"] == "negative").sum())

# cleaning steps
stemmer = ISRIStemmer()


def remove_diacritics(text):
    return re.sub(r"[ً-ْ]", "", text)


def unify_alef(text):
    return re.sub(r"[أإآ]", "ا", text)


def isri(text):
    return " ".join(stemmer.stem(w) for w in text.split())


def all_steps(text):
    return isri(unify_alef(remove_diacritics(text)))


options = {"raw": lambda t: t, "diacritics": remove_diacritics, "alef": unify_alef, "isri": isri,
           "all steps": all_steps}

# 2. compare the options with TF-IDF, a linear SVM, 5-fold cross-validation (repeated 5 times) and macro-F1
y = df["sentiment"].values
folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(df, y))
scores = {}
for name, clean in options.items():
    X = df["tweet"].astype(str).apply(clean).values
    fold_scores = []
    for train, test in folds:
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LinearSVC(class_weight="balanced"))
        model.fit(X[train], y[train])
        fold_scores.append(f1_score(y[test], model.predict(X[test]), average="macro"))
    scores[name] = np.array(fold_scores)
    print(f"{name:12} macro-F1 = {scores[name].mean():.3f}")

best = max(["diacritics", "alef", "isri"], key=lambda k: scores[k].mean())
print("helps the most:", best)

# 3. is all steps vs raw bigger than chance? folds overlap, so use the corrected t-test (Nadeau and Bengio)
diff = scores["all steps"] - scores["raw"]
n = len(diff)
n_test = len(folds[0][1])
n_train = len(folds[0][0])
t = diff.mean() / np.sqrt((1 / n + n_test / n_train) * diff.var(ddof=1))
p = 2 * stats.t.sf(abs(t), n - 1)
print(f"all steps - raw = {diff.mean():+.3f}, p = {p:.3f}")
print("clear difference" if p < 0.05 else "no clear difference")

# 4. train on all the data with the best option and predict two sentences
clean = options[best]
final = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LinearSVC(class_weight="balanced"))
final.fit(df["tweet"].astype(str).apply(clean), y)
sentences = ["الخدمة كانت ممتازة والاكل طيب", "هاد القرار ظالم ومرفوض"]
predictions = final.predict([clean(s) for s in sentences])
print(list(zip(sentences, predictions)))

# 5. save the results
out = pd.DataFrame({"option": list(scores), "macro_f1": [s.mean() for s in scores.values()]})
out.to_csv("task_b_results.csv", index=False, encoding="utf-8-sig")
print("saved task_b_results.csv")
