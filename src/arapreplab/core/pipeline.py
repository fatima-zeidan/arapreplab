"""Preprocessing configuration: which steps, stopwords, which stemmer, negation marking."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

from .negation import mark_negation
from .normalize import STEP_ORDER, apply_steps
from .stemming import STEMMERS, stem_text
from .stopwords import ARABIC_STOPWORDS, remove_stopwords

#: Names used for the stopword and negation factors in experiments (they are not text steps).
STOPWORDS_KEY = "remove_stopwords"
NEGATION_KEY = "mark_negation"


@dataclass(frozen=True)
class PreprocessConfig:
    """An immutable preprocessing configuration.

    Attributes:
        steps: enabled normalization steps (any subset of ``STEP_ORDER``).
        stopwords: whether to remove Arabic stopwords.
        stemmer: ``"none"``, ``"light"`` or ``"isri"``.
        negation: whether to mark the words after a negation (applied last,
            after stemming, so the stemmer never sees the NEG_ tag).
    """

    steps: Tuple[str, ...] = field(default_factory=tuple)
    stopwords: bool = False
    stemmer: str = "none"
    negation: bool = False

    def __post_init__(self) -> None:
        bad = set(self.steps) - set(STEP_ORDER)
        if bad:
            raise ValueError(f"Unknown steps: {sorted(bad)}")
        if self.stemmer not in STEMMERS:
            raise ValueError(f"Unknown stemmer: {self.stemmer!r}")
        # canonical ordering so equal configs compare/hash equal
        object.__setattr__(self, "steps", tuple(k for k in STEP_ORDER if k in set(self.steps)))

    def factors(self) -> Dict[str, object]:
        """Return the configuration as a flat factor -> level mapping."""
        d: Dict[str, object] = {k: (k in self.steps) for k in STEP_ORDER}
        d[STOPWORDS_KEY] = self.stopwords
        d[NEGATION_KEY] = self.negation
        d["stemmer"] = self.stemmer
        return d

    @property
    def key(self) -> str:
        """Short, stable identifier (used for caching and reports)."""
        parts = list(self.steps) + (["stopwords"] if self.stopwords else [])
        if self.stemmer != "none":
            parts.append(f"stem={self.stemmer}")
        if self.negation:
            parts.append("negation")
        return "|".join(parts) if parts else "raw"

    def label(self) -> str:
        """Human-readable description."""
        if not self.steps and not self.stopwords and self.stemmer == "none" and not self.negation:
            return "Raw text (no cleaning)"
        bits = [s.replace("_", " ") for s in self.steps]
        if self.stopwords:
            bits.append("remove stopwords")
        if self.stemmer != "none":
            bits.append(f"{self.stemmer} stemming")
        if self.negation:
            bits.append("mark negation")
        return ", ".join(bits)

    def to_dict(self) -> Dict[str, object]:
        """The configuration as a plain dict, for reports and sessions."""
        d = asdict(self)
        d["steps"] = list(self.steps)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "PreprocessConfig":
        """Rebuild a configuration saved with to_dict."""
        return cls(steps=tuple(d.get("steps", ())), stopwords=bool(d.get("stopwords", False)),
                   stemmer=str(d.get("stemmer", "none")), negation=bool(d.get("negation", False)))

    def apply(self, text: str) -> str:
        """Preprocess one text."""
        text = apply_steps("" if text is None else str(text), list(self.steps))
        if self.stopwords:
            # normalize the stopword list with the same steps so they still match
            text = remove_stopwords(text, _normalized_stopwords(self.steps))
        text = stem_text(text, self.stemmer)
        return mark_negation(text) if self.negation else text

    def transform(self, texts: Iterable[str]) -> List[str]:
        """Preprocess many texts."""
        return [self.apply(t) for t in texts]


_STOP_CACHE: Dict[Tuple[str, ...], frozenset] = {}


def _normalized_stopwords(steps: Sequence[str]) -> frozenset:
    key = tuple(steps)
    if key not in _STOP_CACHE:
        _STOP_CACHE[key] = frozenset(apply_steps(w, list(steps)) for w in ARABIC_STOPWORDS)
    return _STOP_CACHE[key]


def full_config(steps: Sequence[str] = STEP_ORDER, stopwords: bool = True, stemmer: str = "none") -> PreprocessConfig:
    """Convenience: every listed step enabled."""
    return PreprocessConfig(steps=tuple(steps), stopwords=stopwords, stemmer=stemmer)
