"""Data audit: catch problems that make results look better than they are."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

from .dialect import DIALECT_FUNCTION_WORDS, PROTECTED, _lookup_key
from .labels import clean_labels
from .normalize import STEP_ORDER, apply_steps

_ARABIC = re.compile(r"[\u0600-\u06FF]")
_LATIN = re.compile(r"[A-Za-z]")
# Arabizi words: lowercase Latin letters with one or two of the digits used for Arabic
# sounds (2, 3, 5, 6, 7, 8, 9) sitting next to a letter, e.g. 7abibi, 3am, ba6i2.
_ARABIZI_WORD = re.compile(r"^[A-Za-z]?[a-z]*(?:[a-z][235-9]|[235-9][a-z])[a-z0-9]*$")
_NOT_WORDS = re.compile(r"(https?://\S+|www\.\S+|\S+@\S+|[@#]\w+)")


def _is_arabizi_word(token: str) -> bool:
    return (2 <= len(token) <= 20 and bool(_ARABIZI_WORD.match(token))
            and sum(ch.isdigit() for ch in token) <= 2)


def has_arabizi(text: str) -> bool:
    """True when the text contains at least one Arabizi-looking word (links, mentions and hashtags are ignored)."""
    cleaned = _NOT_WORDS.sub(" ", text)
    return any(_is_arabizi_word(t.strip(".,!?;:()\"'")) for t in cleaned.split())


@dataclass
class AuditReport:
    n_rows: int
    n_empty: int
    class_counts: Dict[str, int]
    imbalance_ratio: float
    majority_accuracy: float
    exact_duplicates: int
    normalized_duplicates: int
    conflicting_duplicates: int
    arabic_script_share: float
    arabizi_rows: int
    latin_only_rows: int
    short_rows: int
    mean_tokens: float
    warnings: List[str] = field(default_factory=list)
    dialect_rows: int = 0
    dialect_words: List[List[object]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        """The audit as a plain dict, for the JSON report."""
        return asdict(self)


# Dialect words that are also common in MSA or have another everyday meaning are not counted.
_AMBIGUOUS = frozenset("حق ذا ذي عم ع ح شي حال كيف دول ترى هادي اي".split())


def _dialect_keys() -> Dict[str, str]:
    """Lookup form -> dialect word, for the words that mark informal dialect writing."""
    out: Dict[str, str] = {}
    for words in DIALECT_FUNCTION_WORDS.values():
        for w in words:
            if w not in PROTECTED and w not in _AMBIGUOUS:
                out.setdefault(_lookup_key(w), w)
    return out


def dialect_profile(texts: Sequence[str], top: int = 8) -> tuple:
    """How many texts contain common dialect words, and which of those words are most frequent.

    This is a rough sign of how much dialect is in the data, not a dialect classifier: it only sees the
    short word lists in :mod:`arapreplab.core.dialect`.
    """
    keys = _dialect_keys()
    rows = 0
    found: Counter = Counter()
    for t in texts:
        hits = [keys[k] for k in (_lookup_key(w) for w in str(t).split()) if k in keys]
        if hits:
            rows += 1
            found.update(hits)
    return rows, [[w, n] for w, n in found.most_common(top)]


def audit_dataset(texts: Sequence[str], labels: Optional[Sequence[object]] = None,
                  short_threshold: int = 3) -> AuditReport:
    """Summarize data quality and flag leakage/imbalance risks."""
    texts = ["" if t is None else str(t) for t in texts]
    n = len(texts)
    n_empty = sum(1 for t in texts if not t.strip())
    tokens = [len(t.split()) for t in texts]
    exact = n - len(set(texts))

    norm = [apply_steps(t, STEP_ORDER) for t in texts]
    norm_dupes = n - len(set(norm))

    conflicts = 0
    class_counts: Dict[str, int] = {}
    majority = 0.0
    ratio = 1.0
    if labels is not None:
        labs, merged = clean_labels(labels)
        if len(labs) != n:
            raise ValueError("texts and labels must have the same length")
        cc = Counter(labs)
        class_counts = dict(cc.most_common())
        majority = max(cc.values()) / n if n else 0.0
        ratio = max(cc.values()) / max(1, min(cc.values())) if cc else 1.0
        groups = defaultdict(set)
        for t, lab in zip(norm, labs):
            if t:
                groups[t].add(lab)
        conflicts = sum(1 for s in groups.values() if len(s) > 1)

    arabic_chars = sum(len(_ARABIC.findall(t)) for t in texts)
    letters = arabic_chars + sum(len(_LATIN.findall(t)) for t in texts)
    arabizi = sum(1 for t in texts if has_arabizi(t))
    latin_only = sum(1 for t in texts if _LATIN.search(t) and not _ARABIC.search(t))
    short = sum(1 for k in tokens if 0 < k < short_threshold)
    dialect_rows, dialect_words = dialect_profile(texts)

    warnings: List[str] = []
    if labels is not None and merged:
        pairs = sorted({f"'{a}' → '{b}'" for a, b in merged.items()})
        warnings.append("Some labels differed only in spaces or capital letters and were merged: "
                        + ", ".join(pairs[:6]) + (" ..." if len(pairs) > 6 else "") + ".")
    if labels is not None and min(class_counts.values(), default=0) < 5:
        tiny = [f"'{c}' ({k})" for c, k in class_counts.items() if k < 5]
        warnings.append(f"Classes with fewer than 5 texts: {', '.join(tiny)}. The experiment needs at least one "
                        "text per fold in every class, so remove or merge them first.")
    if n_empty:
        warnings.append(f"{n_empty} empty texts will be ignored by most models.")
    if norm_dupes > 0.05 * n:
        warnings.append(f"{norm_dupes} near-duplicate texts ({norm_dupes / max(n, 1):.0%}); duplicates "
                        "split across train/test folds inflate scores.")
    if conflicts:
        warnings.append(f"{conflicts} texts appear with different labels (label noise).")
    if ratio >= 3:
        warnings.append(f"Imbalanced classes (ratio {ratio:.1f}:1); use macro-F1, not accuracy. "
                        f"Always predicting the majority class already gives {majority:.0%} accuracy.")
    if arabizi > 0.05 * n:
        warnings.append(f"{arabizi} rows contain Arabizi (e.g. '7abibi'); Arabic-script steps will not "
                        "normalize them.")
    if letters and arabic_chars / letters < 0.5:
        warnings.append("Less than half of the letters are Arabic script; is the text column correct?")

    return AuditReport(
        n_rows=n, n_empty=n_empty, class_counts=class_counts, imbalance_ratio=float(ratio),
        majority_accuracy=float(majority), exact_duplicates=exact, normalized_duplicates=norm_dupes,
        conflicting_duplicates=conflicts,
        arabic_script_share=float(arabic_chars / letters) if letters else 0.0,
        arabizi_rows=arabizi, latin_only_rows=latin_only, short_rows=short,
        mean_tokens=float(sum(tokens) / n) if n else 0.0, warnings=warnings,
        dialect_rows=dialect_rows, dialect_words=dialect_words,
    )
