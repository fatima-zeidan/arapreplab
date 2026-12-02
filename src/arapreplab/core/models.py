"""Model and feature registries (all scikit-learn, CPU only)."""
from __future__ import annotations

from typing import Callable, Dict

from sklearn.base import ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def _logreg(seed: int) -> ClassifierMixin:
    return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)


def _svm(seed: int) -> ClassifierMixin:
    return LinearSVC(class_weight="balanced", random_state=seed)


def _cnb(seed: int) -> ClassifierMixin:  # deterministic, seed unused
    return ComplementNB()


MODELS: Dict[str, Callable[[int], ClassifierMixin]] = {
    "svm": _svm,
    "logreg": _logreg,
    "complement_nb": _cnb,
}

MODEL_LABELS = {
    "svm": "Linear SVM",
    "logreg": "Logistic regression",
    "complement_nb": "Complement naive Bayes",
}

FEATURES: Dict[str, Dict[str, object]] = {
    "word_1_2": {"analyzer": "word", "ngram_range": (1, 2), "min_df": 1, "sublinear_tf": True},
    "word_1": {"analyzer": "word", "ngram_range": (1, 1), "min_df": 1, "sublinear_tf": True},
    "char_2_5": {"analyzer": "char_wb", "ngram_range": (2, 5), "min_df": 2, "sublinear_tf": True},
}

FEATURE_LABELS = {
    "word_1_2": "Word unigrams + bigrams (TF-IDF)",
    "word_1": "Word unigrams (TF-IDF)",
    "char_2_5": "Character 2-5-grams (TF-IDF)",
}


def register_model(name: str, factory: Callable[[int], ClassifierMixin], label: str = "") -> None:
    """Register a custom scikit-learn compatible classifier factory ``seed -> estimator``."""
    MODELS[name] = factory
    MODEL_LABELS[name] = label or name


def build_pipeline(model: str = "svm", features: str = "word_1_2", seed: int = 42) -> Pipeline:
    """TF-IDF + classifier. The vectorizer is fitted inside each CV fold (no leakage)."""
    if model not in MODELS:
        raise KeyError(f"Unknown model {model!r}; choose from {list(MODELS)}")
    if features not in FEATURES:
        raise KeyError(f"Unknown features {features!r}; choose from {list(FEATURES)}")
    params = dict(FEATURES[features])
    if params["analyzer"] == "word":
        params["token_pattern"] = r"(?u)\b\w+\b"  # keep one-letter words such as و
    vec = TfidfVectorizer(**params)
    return Pipeline([("tfidf", vec), ("clf", MODELS[model](seed))])
