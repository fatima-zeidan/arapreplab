"""Compare TF-IDF with a pretrained Arabic BERT model on the same folds.

This answers a question users ask after the experiment: would a transformer do better on my data?
The BERT model is used frozen. Each text is turned into one vector (the mean of its token vectors),
and a logistic regression is trained on those vectors inside each fold. Because the BERT model never
sees the labels, computing the vectors once for all texts does not leak the test folds. The TF-IDF side
uses the cleaning setup and model you chose, on exactly the same folds, so the two can be compared
with the same corrected t-test as the rest of the tool.

BERT gets the text with only links, e-mails and mentions removed. Stemming or stripping letters would
damage the input these models were trained on.

The model is downloaded from Hugging Face the first time (about 500 MB) and then loads from the local
cache, so later runs work offline. Needs ``pip install "arapreplab[bert]"`` (torch and transformers).
"""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .experiment import METRICS, ExperimentCancelled, ExperimentSettings, _scores
from .labels import check_classes, label_array
from .models import build_pipeline
from .pipeline import PreprocessConfig
from .stats import corrected_resampled_ttest

# We only use the PyTorch side of transformers. Without this, it also loads TensorFlow when that is
# installed, which is slow and prints messages that have nothing to do with us.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# The default wait of 10 seconds is too short on slow connections; a big model then fails halfway.
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

ProgressFn = Callable[[int, int, str], None]
StopFn = Callable[[], bool]

#: Models offered in the app. Any other Hugging Face BERT-style model name or a local folder also works.
TRANSFORMERS: Dict[str, Dict[str, str]] = {
    "camelbert_mix": {"name": "CAMeL-Lab/bert-base-arabic-camelbert-mix",
                      "label": "CAMeLBERT-Mix (MSA, dialects and classical Arabic)"},
    "arabert": {"name": "aubmindlab/bert-base-arabertv02", "label": "AraBERT v0.2 base (mostly MSA)"},
    "marbert": {"name": "UBC-NLP/MARBERTv2", "label": "MARBERTv2 (trained on dialect tweets)"},
}

BERT_INPUT = PreprocessConfig(steps=("remove_noise",))

_CACHE: Dict[str, np.ndarray] = {}


def is_available() -> bool:
    """True if torch and transformers can be imported."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def _require() -> None:
    if not is_available():
        raise ImportError('This needs torch and transformers. Install them with: pip install "arapreplab[bert]"')


def model_name(key_or_name: str) -> str:
    """Hugging Face name for one of the keys in TRANSFORMERS; anything else is returned unchanged."""
    return TRANSFORMERS.get(key_or_name, {}).get("name", key_or_name)


def embed_texts(texts: Sequence[str], model: str, batch_size: int = 16, max_length: int = 128,
                local_files_only: bool = False, progress: Optional[ProgressFn] = None,
                should_stop: Optional[StopFn] = None) -> np.ndarray:
    """One vector per text: the mean of the last-layer token vectors, padding left out.

    Args:
        texts: the texts, used as they are.
        model: a key of TRANSFORMERS, a Hugging Face model name, or a local folder.
        batch_size: texts per forward pass. Lower it if the computer runs out of memory.
        max_length: longer texts are cut to this many tokens.
        local_files_only: do not try to download; use the local cache or folder only.
        progress: optional callback ``(done, total, message)``.
        should_stop: optional callable; return True to cancel.
    """
    _require()
    import torch
    from transformers import AutoModel, AutoTokenizer

    name = model_name(model)
    texts = ["" if t is None else str(t) for t in texts]
    key = hashlib.sha1("\x1f".join([name, str(max_length)] + texts).encode("utf-8")).hexdigest()
    if key in _CACHE:
        return _CACHE[key]

    tok = AutoTokenizer.from_pretrained(name, local_files_only=local_files_only)
    net = AutoModel.from_pretrained(name, local_files_only=local_files_only)
    net.eval()
    # sorting by length means less padding, which makes CPU runs much faster
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), net.config.hidden_size), dtype=np.float32)
    n_batches = (len(texts) + batch_size - 1) // batch_size
    with torch.no_grad():
        for b in range(n_batches):
            if should_stop and should_stop():
                raise ExperimentCancelled("Cancelled by user")
            idx = order[b * batch_size:(b + 1) * batch_size]
            enc = tok([texts[i] or "." for i in idx], padding=True, truncation=True, max_length=max_length,
                      return_tensors="pt")
            hidden = net(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            out[idx] = vec.numpy()
            if progress:
                progress(b + 1, n_batches, f"BERT vectors: batch {b + 1}/{n_batches}")
    _CACHE[key] = out
    return out


@dataclass
class TransformerComparison:
    model: str
    tfidf_label: str
    metric: str
    tfidf_folds: Dict[str, List[float]]
    bert_folds: Dict[str, List[float]]
    test: Dict[str, float]
    n_docs: int
    embed_seconds: float
    runtime_s: float
    warnings: List[str] = field(default_factory=list)

    def mean(self, side: str, metric: Optional[str] = None) -> float:
        """Mean score of ``"tfidf"`` or ``"bert"``."""
        folds = self.tfidf_folds if side == "tfidf" else self.bert_folds
        return float(np.mean(folds[metric or self.metric]))

    @property
    def verdict(self) -> str:
        """``"BERT is better"``, ``"TF-IDF is better"`` or ``"no clear difference"``."""
        if self.test["p_value"] >= 0.05:
            return "no clear difference"
        return "BERT is better" if self.test["mean_diff"] > 0 else "TF-IDF is better"

    def to_dict(self) -> Dict[str, object]:
        """The comparison as a plain dict, for the JSON report."""
        return {"model": self.model, "tfidf_setup": self.tfidf_label, "metric": self.metric,
                "tfidf_mean": self.mean("tfidf"), "bert_mean": self.mean("bert"), "test": self.test,
                "verdict": self.verdict, "tfidf_folds": self.tfidf_folds, "bert_folds": self.bert_folds,
                "n_docs": self.n_docs, "embed_seconds": self.embed_seconds, "runtime_s": self.runtime_s,
                "warnings": self.warnings}


def compare_with_transformer(texts: Sequence[str], labels: Sequence[object], model: str,
                             tfidf_config: Optional[PreprocessConfig] = None,
                             settings: Optional[ExperimentSettings] = None, max_length: int = 128,
                             batch_size: int = 16, local_files_only: bool = False,
                             progress: Optional[ProgressFn] = None,
                             should_stop: Optional[StopFn] = None) -> TransformerComparison:
    """Score frozen BERT vectors + logistic regression against TF-IDF on the same folds.

    Args:
        texts, labels: the data.
        model: a key of TRANSFORMERS, a Hugging Face model name, or a local folder.
        tfidf_config: cleaning for the TF-IDF side, usually the best setup from the experiment.
        settings: folds, repeats, seed, metric, and the TF-IDF model and features (defaults as in the experiment).
    """
    _require()
    settings = settings or ExperimentSettings()
    tfidf_config = tfidf_config or PreprocessConfig()
    t0 = time.perf_counter()
    texts = ["" if t is None else str(t) for t in texts]
    y = label_array(labels)
    if len(texts) != len(y):
        raise ValueError("texts and labels must have the same length")
    check_classes(y, settings.n_splits)

    splits = list(RepeatedStratifiedKFold(n_splits=settings.n_splits, n_repeats=settings.n_repeats,
                                          random_state=settings.seed).split(np.zeros(len(y)), y))
    n_batches = (len(texts) + batch_size - 1) // batch_size
    total = n_batches + len(splits)

    def embed_progress(done: int, _total: int, message: str) -> None:
        """Report embedding progress against the whole run."""
        if progress:
            progress(done, total, message)

    te = time.perf_counter()
    X_bert = embed_texts(BERT_INPUT.transform(texts), model, batch_size, max_length, local_files_only,
                         embed_progress, should_stop)
    embed_seconds = time.perf_counter() - te
    X_tfidf = np.asarray(tfidf_config.transform(texts), dtype=object)

    tf_folds: Dict[str, List[float]] = {m: [] for m in METRICS}
    bert_folds: Dict[str, List[float]] = {m: [] for m in METRICS}
    for i, (tr, ts) in enumerate(splits, 1):
        if should_stop and should_stop():
            raise ExperimentCancelled("Cancelled by user")
        tf = build_pipeline(settings.model, settings.features, settings.seed).fit(X_tfidf[tr], y[tr])
        for m, v in _scores(y[ts], tf.predict(X_tfidf[ts])).items():
            tf_folds[m].append(v)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced",
                                                                  random_state=settings.seed))
        clf.fit(X_bert[tr], y[tr])
        for m, v in _scores(y[ts], clf.predict(X_bert[ts])).items():
            bert_folds[m].append(v)
        if progress:
            progress(n_batches + i, total, f"fold {i}/{len(splits)}")

    n_train = int(np.mean([len(tr) for tr, _ in splits]))
    n_test = int(np.mean([len(ts) for _, ts in splits]))
    metric = settings.metric
    tt = corrected_resampled_ttest(np.asarray(bert_folds[metric]) - np.asarray(tf_folds[metric]),
                                   n_train, n_test, settings.alpha)
    warnings = []
    if len(splits) < 10:
        warnings.append(f"Only {len(splits)} train/test rounds; use at least 10 before trusting a small gap.")
    return TransformerComparison(
        model=model_name(model), tfidf_label=tfidf_config.label(), metric=metric,
        tfidf_folds=tf_folds, bert_folds=bert_folds,
        test={"mean_diff": tt.mean_diff, "ci_low": tt.ci_low, "ci_high": tt.ci_high, "p_value": tt.p_value},
        n_docs=len(texts), embed_seconds=embed_seconds, runtime_s=time.perf_counter() - t0, warnings=warnings)


def make_tiny_model(folder: Union[str, Path], texts: Sequence[str], hidden_size: int = 32) -> Path:
    """Build a very small, untrained BERT model and tokenizer in a folder.

    Only for tests and for checking the app without internet. Its scores mean nothing.
    """
    _require()
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tk = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tk.normalizer = normalizers.NFKC()
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.train_from_iterator([str(t) for t in texts], trainers.WordPieceTrainer(vocab_size=500,
                                                                             special_tokens=special,
                                                                             show_progress=False))
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                   sep_token="[SEP]", mask_token="[MASK]")
    fast.save_pretrained(folder)
    import torch
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=tk.get_vocab_size(), hidden_size=hidden_size, num_hidden_layers=2,
                     num_attention_heads=2, intermediate_size=hidden_size * 2, max_position_embeddings=256)
    BertModel(cfg).save_pretrained(folder)
    return folder
