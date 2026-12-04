"""Train the chosen configuration on all data and predict new texts."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from .labels import check_classes, label_array
from .models import build_pipeline

EMPTY_TEXTS = ("This cleaning setup removes every word from the texts, so there is nothing left to learn from. "
               "Untick some steps (for example Remove digits or the stopwords) and try again.")


def _fit(pipe: Pipeline, X: Sequence[str], y: np.ndarray) -> Pipeline:
    """Fit, turning scikit-learn's 'empty vocabulary' error into a message people can act on."""
    try:
        return pipe.fit(X, y)
    except ValueError as exc:
        if "empty vocabulary" in str(exc):
            raise ValueError(EMPTY_TEXTS) from exc
        raise
from .pipeline import PreprocessConfig


@dataclass
class FinalModel:
    config: PreprocessConfig
    pipeline: Pipeline
    model: str
    features: str
    seed: int

    def predict(self, texts: Sequence[str]) -> List[str]:
        """Clean the texts the same way as in training, then predict their labels."""
        return [str(p) for p in self.pipeline.predict(self.config.transform(texts))]

    def save(self, path: Union[str, Path]) -> Path:
        """Save the model, its cleaning configuration and settings with joblib."""
        path = Path(path)
        joblib.dump({"config": self.config.to_dict(), "pipeline": self.pipeline, "model": self.model,
                     "features": self.features, "seed": self.seed}, path)
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FinalModel":
        """Load a model saved with save."""
        d = joblib.load(path)
        return cls(PreprocessConfig.from_dict(d["config"]), d["pipeline"], d["model"], d["features"], d["seed"])


def train_final(texts: Sequence[str], labels: Sequence[object], config: PreprocessConfig,
                model: str = "svm", features: str = "word_1_2", seed: int = 42) -> FinalModel:
    """Fit preprocessing + TF-IDF + classifier on the whole dataset."""
    pipe = build_pipeline(model, features, seed)
    _fit(pipe, np.asarray(config.transform(texts), dtype=object), label_array(labels))
    return FinalModel(config, pipe, model, features, seed)


@dataclass
class ModelCheck:
    """Held-out predictions for every text, from one round of stratified k-fold."""

    classes: List[str]
    matrix: List[List[int]]
    scores: dict
    mistakes: List[Tuple[str, str, str]]
    n_splits: int

    def table(self) -> str:
        """Confusion matrix as plain text: rows are the true labels, columns the predictions."""
        w = max(8, *(len(c) for c in self.classes)) + 2
        lines = ["true \\ predicted".ljust(w + 4) + "".join(c.rjust(w) for c in self.classes)]
        for c, row in zip(self.classes, self.matrix):
            lines.append(c.ljust(w + 4) + "".join(str(v).rjust(w) for v in row))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """The check as a plain dict, without the list of mistakes."""
        return {"classes": self.classes, "matrix": self.matrix, "scores": self.scores, "n_splits": self.n_splits,
                "n_mistakes": len(self.mistakes)}


def check_model(texts: Sequence[str], labels: Sequence[object], config: PreprocessConfig, model: str = "svm",
                features: str = "word_1_2", seed: int = 42, n_splits: int = 5) -> ModelCheck:
    """Predict every text with a model that did not see it, and collect the mistakes.

    Each text is predicted by a model trained on the other folds, so the confusion matrix shows how the
    setup does on new data, not on the data it was trained on.
    """
    texts = ["" if t is None else str(t) for t in texts]
    y = label_array(labels)
    check_classes(y, n_splits)
    Xp = np.asarray(config.transform(texts), dtype=object)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    if not any(t.strip() for t in Xp):
        raise ValueError(EMPTY_TEXTS)
    try:
        pred = cross_val_predict(build_pipeline(model, features, seed), Xp, y, cv=cv)
    except ValueError as exc:
        if "empty vocabulary" in str(exc):
            raise ValueError(EMPTY_TEXTS) from exc
        raise
    classes = sorted(np.unique(y).tolist())
    matrix = confusion_matrix(y, pred, labels=classes).tolist()
    scores = {"f1_macro": float(f1_score(y, pred, average="macro")), "accuracy": float(accuracy_score(y, pred))}
    mistakes = [(t, str(a), str(b)) for t, a, b in zip(texts, y, pred) if a != b]
    return ModelCheck(classes, matrix, scores, mistakes, n_splits)
