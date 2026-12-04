"""Arabic stemmers.

* ``light``: a light stemmer following Larkey et al.'s *light10* rules
  (prefix/suffix stripping, no root extraction). Implemented here so the
  package does not depend on GPL-licensed stemmers.
* ``isri``: the ISRI root-based stemmer (Taghva et al., 2005) from NLTK
  (Apache-2.0).
* ``none``: tokens are left unchanged.
"""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Callable, Dict, List

from .negation import is_negation

if TYPE_CHECKING:
    from nltk.stem.isri import ISRIStemmer

# light10 rules (Larkey, Ballesteros & Connell, 2007)
_PREFIXES = ["وال", "بال", "كال", "فال", "لل", "ال"]
_SUFFIXES = ["ها", "ان", "ات", "ون", "ين", "يه", "ية", "ه", "ة", "ي"]


def light_stem_word(word: str) -> str:
    """Light-stem a single Arabic word with the light10 rules.

    An initial و is removed if at least 3 letters remain, then one definite article (if at least 2 letters
    remain), then the suffix list is gone through once, in order, removing each suffix found at the end if at
    least 2 letters remain.
    """
    if len(word) >= 4 and word.startswith("و"):
        word = word[1:]
    for p in _PREFIXES:
        if word.startswith(p) and len(word) - len(p) >= 2:
            word = word[len(p):]
            break
    # one pass through the suffix list, in order, as in Larkey et al.: each suffix is tried once
    for s in _SUFFIXES:
        if word.endswith(s) and len(word) - len(s) >= 2:
            word = word[: -len(s)]
    return word


@lru_cache(maxsize=1)
def _isri() -> "ISRIStemmer":
    from nltk.stem.isri import ISRIStemmer  # imported lazily (slow import)

    return ISRIStemmer()


@lru_cache(maxsize=200_000)
def isri_stem_word(word: str) -> str:
    """Root-stem a single Arabic word with ISRI (non-Arabic tokens unchanged)."""
    if not any("؀" <= ch <= "ۿ" for ch in word):
        return word
    return _isri().stem(word)


STEMMERS: Dict[str, Callable[[str], str]] = {
    "none": lambda w: w,
    "light": light_stem_word,
    "isri": isri_stem_word,
}

STEMMER_LABELS = {
    "none": "No stemming",
    "light": "Light stemming (light10)",
    "isri": "Root stemming (ISRI)",
}


def stem_text(text: str, stemmer: str = "none") -> str:
    """Stem every whitespace token of ``text``.

    Negation words are left as they are. Both stemmers would otherwise cut
    dialect negations such as مفيش or مافي down to something else, and the
    sentence would lose its "not".
    """
    if stemmer not in STEMMERS:
        raise KeyError(f"Unknown stemmer {stemmer!r}; choose from {list(STEMMERS)}")
    if stemmer == "none":
        return text
    fn = STEMMERS[stemmer]
    tokens: List[str] = text.split()
    return " ".join(t if is_negation(t) else fn(t) for t in tokens)
