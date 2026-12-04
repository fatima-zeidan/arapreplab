"""Topic modelling (NMF on TF-IDF, or LDA on counts)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .negation import MARK, is_negation
from .pipeline import PreprocessConfig


@dataclass
class Topic:
    index: int
    words: List[str]
    weights: List[float]
    n_docs: int


@dataclass
class TopicResult:
    method: str
    n_topics: int
    topics: List[Topic]
    doc_topics: List[int]
    config: Dict[str, object]

    def to_dict(self) -> Dict[str, object]:
        """The topics as a plain dict, without the per-text weights."""
        d = asdict(self)
        d.pop("doc_topics")
        return d


def fit_topics(texts: Sequence[str], config: Optional[PreprocessConfig] = None, n_topics: int = 5,
               method: str = "nmf", n_top_words: int = 10, seed: int = 42,
               max_features: int = 5000) -> TopicResult:
    """Fit a topic model on preprocessed texts."""
    if method not in ("nmf", "lda"):
        raise ValueError("method must be 'nmf' or 'lda'")
    config = config or PreprocessConfig()
    # Negations are kept by cleaning because they flip sentiment, but they say nothing about what a text is
    # about, so they would only crowd the topics. The NEG_ mark is dropped so "NEG_حلو" counts as "حلو".
    docs = [" ".join(w[len(MARK):] if w.startswith(MARK) else w for w in d.split() if not is_negation(w))
            for d in config.transform(texts)]
    keep = [i for i, d in enumerate(docs) if d.strip()]
    if len(keep) < n_topics:
        raise ValueError("Not enough non-empty documents for this number of topics.")
    docs_kept = [docs[i] for i in keep]
    tp = r"(?u)\b\w\w+\b"
    min_df = 2 if len(docs_kept) >= 50 else 1
    if method == "nmf":
        vec = TfidfVectorizer(max_features=max_features, min_df=min_df, token_pattern=tp)
        X = vec.fit_transform(docs_kept)
        model = NMF(n_components=n_topics, random_state=seed, init="nndsvda", max_iter=500)
    else:
        vec = CountVectorizer(max_features=max_features, min_df=min_df, token_pattern=tp)
        X = vec.fit_transform(docs_kept)
        model = LatentDirichletAllocation(n_components=n_topics, random_state=seed, learning_method="batch")
    W = model.fit_transform(X)
    vocab = np.asarray(vec.get_feature_names_out())
    dominant = W.argmax(axis=1)
    all_dom = [-1] * len(docs)
    for i, k in zip(keep, dominant):
        all_dom[i] = int(k)
    topics = []
    for k, comp in enumerate(model.components_):
        top = comp.argsort()[::-1][:n_top_words]
        topics.append(Topic(k, vocab[top].tolist(), [float(x) for x in comp[top]], int((dominant == k).sum())))
    return TopicResult(method, n_topics, topics, all_dom, config.to_dict())
