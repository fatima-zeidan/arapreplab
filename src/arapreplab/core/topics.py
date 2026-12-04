"""Topic modelling (NMF on TF-IDF, or LDA on counts).

Topics are found on the cleaned texts, but very common words (stopwords, dialect function words and
negations) are always left out, because they say nothing about what a text is about. When a stemmer is
used, the model works on stems and roots; each one is shown as the most common original word behind it,
so a topic reads as real words (مطعم rather than طعم).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .dialect import DIALECT_FUNCTION_WORDS, _lookup_key
from .negation import MARK, is_negation
from .pipeline import PreprocessConfig
from .stopwords import ARABIC_STOPWORDS


@dataclass
class Topic:
    """One topic: ``words`` are what people read, ``terms`` are the model's features (stems if stemming)."""

    index: int
    words: List[str]
    weights: List[float]
    n_docs: int
    terms: List[str] = field(default_factory=list)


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


# Joining words that crowd topics but are not in the cleaning stopword list (so the experiment is unchanged).
_TOPIC_ONLY = frozenset("لكن لكنه لكنها انه انها انهم انو انهو".split())


def _common_keys() -> frozenset:
    """Stopwords, dialect function words and a few joining words, in a spelling-insensitive form."""
    words = set(ARABIC_STOPWORDS) | _TOPIC_ONLY
    for group in DIALECT_FUNCTION_WORDS.values():
        words |= group
    return frozenset(_lookup_key(w) for w in words)


def _is_common(word: str, keys: frozenset) -> bool:
    key = _lookup_key(word)
    return key in keys or (len(key) > 2 and key[0] == "و" and key[1:] in keys)


def _readable_forms(texts: Sequence[str], config: PreprocessConfig) -> Dict[str, str]:
    """For every cleaned word, the original word it most often comes from."""
    counts: Dict[str, Counter] = defaultdict(Counter)
    raw = Counter(w for t in texts for w in str(t).split())
    single = PreprocessConfig(steps=config.steps, stopwords=False, stemmer=config.stemmer)
    for word, n in raw.items():
        out = single.apply(word).split()
        if len(out) == 1:
            counts[out[0]][word.strip(".,!?؟،؛:()\"'«»")] += n
    return {term: c.most_common(1)[0][0] or term for term, c in counts.items()}


def fit_topics(texts: Sequence[str], config: Optional[PreprocessConfig] = None, n_topics: int = 5,
               method: str = "nmf", n_top_words: int = 10, seed: int = 42,
               max_features: int = 5000) -> TopicResult:
    """Fit a topic model on preprocessed texts."""
    if method not in ("nmf", "lda"):
        raise ValueError("method must be 'nmf' or 'lda'")
    config = config or PreprocessConfig()
    texts = ["" if t is None else str(t) for t in texts]
    keys = _common_keys()
    # The NEG_ mark is dropped so "NEG_حلو" counts as "حلو"; negations themselves are left out.
    docs = [" ".join(w[len(MARK):] if w.startswith(MARK) else w for w in d.split()
                     if not is_negation(w) and not _is_common(w, keys))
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
    readable = _readable_forms(texts, config)
    dominant = W.argmax(axis=1)
    all_dom = [-1] * len(docs)
    for i, k in zip(keep, dominant):
        all_dom[i] = int(k)
    topics = []
    for k, comp in enumerate(model.components_):
        top = comp.argsort()[::-1][:n_top_words]
        terms = vocab[top].tolist()
        topics.append(Topic(k, [readable.get(t, t) for t in terms], [float(x) for x in comp[top]],
                            int((dominant == k).sum()), terms))
    return TopicResult(method, n_topics, topics, all_dom, config.to_dict())
