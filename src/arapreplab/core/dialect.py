"""Dialect-aware preprocessing for informal Arabic (Levantine, Egyptian, Gulf, Maghrebi).

Two steps are offered. Both are rule based and conservative so they can be
checked by hand and switched on or off in an experiment.

* ``remove_dialect_function_words`` drops frequent dialect function words
  (question words, demonstratives, aspect and future particles). Negations
  such as ما، مش، مو، مب are kept on purpose because they carry sentiment.
* ``normalize_dialect_clitics`` undoes two very common colloquial spellings:
  the progressive/indicative "b-" prefix on verbs (بيحكي -> يحكي, بنصح -> نصح)
  and the contraction of على + ال (عالبحر -> البحر).

The word lists are short and reviewable on purpose. Users who need more can
edit them or pass their own list.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, FrozenSet, Iterable

DIALECT_FUNCTION_WORDS: Dict[str, FrozenSet[str]] = {
    "levantine": frozenset(
        "شو هيك هيدا هيدي هيدول هاد هاي هدول هون هونيك هلق هلأ هلا كمان بس عم رح لح ح يعني منشان مشان "
        "ليش وين كيف قديش أديش اديش تبع تبعي تبعك تبعو يلي اللي ع".split()
    ),
    "egyptian": frozenset(
        "ايه إيه ازاي إزاي فين امتى إمتى كده كدا دلوقتي دلوقت بتاع بتاعة بتاعت بتوع ده دي دول عشان علشان "
        "بقى بقه يعني اللي برضه برضو".split()
    ),
    "gulf": frozenset(
        "شلون وش ايش إيش وين الحين هذي ذي ذا هذولا اللي عشان ترى يعني حق حقي حقك".split()
    ),
    "maghrebi": frozenset(
        "واش كيفاش علاش فاش شكون دابا دروك هاد هادي هادو ديال ديالي ديالك تاع شي راه راهي".split()
    ),
}

#: Negations that must never be removed.
PROTECTED = frozenset("ما مش مو مب ماشي مافي مفيش ماكانش لا لم لن ليس".split())

# b- before the letter that starts a present-tense verb (ي ت ن أ). Words starting with با are left alone:
# far more of them are nouns (بارد، باقي، بارك) than verbs such as باكل.
_IMPERFECT_B = re.compile(r"^ب(?=[يتنأ][\u0621-\u064A]{2,})")
_ALA_AL = re.compile(r"^عال(?=[\u0621-\u064A]{3,})")

# Common nouns and particles that start like a b- verb or a عال contraction but are not.
_B_EXCEPTIONS = frozenset(
    "بيروت بيت بيوت بيتي بيتك بيان بيانات بين بينما بيننا بينهم بينكم بنات بنت بنتي بناية بنايات بنك بنوك "
    "بنزين بتول بيئة بيئه بيع بيض بيضاء بيضا بيانو بيجامة بيتزا بنطلون بندورة بندوره بنفسج بنفسجي بيرة "
    "بيره باب ابواب بار بال بالي بالك بالنسبة بالنسبه بالضبط بالتأكيد بالتاكيد بناء بناءه بنائه بنائها "
    "بنغازي بيئي بيئية بيئيه بيضه بيضة بنود بنادق بيبر بيونسيه بيكاسو بيليه بتاع بتاعة بتاعه بتاعت بتاعي "
    "بتاعك بتاعها بتاعهم بتوع بنها بنزيما".split()
)
_ALA_EXCEPTION_PREFIXES = ("عالم", "عالي", "عالج")


def _lookup_key(word: str) -> str:
    """Spelling-insensitive key so the lists match after or before normalization."""
    word = re.sub(r"[\u064B-\u0652\u0670\u0640]", "", word)
    word = re.sub(r"[\u0622\u0623\u0625\u0671]", "\u0627", word)
    return word.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")


@lru_cache(maxsize=1)
def _b_exception_keys() -> FrozenSet[str]:
    """The exceptions in lookup form, so they also match after the other cleaning steps."""
    return frozenset(_lookup_key(w) for w in _B_EXCEPTIONS)


@lru_cache(maxsize=8)
def _keys(dialects: tuple) -> FrozenSet[str]:
    words = set()
    for d in dialects:
        words |= DIALECT_FUNCTION_WORDS[d]
    return frozenset(_lookup_key(w) for w in words if w not in PROTECTED)


def remove_dialect_function_words(text: str, dialects: Iterable[str] = tuple(DIALECT_FUNCTION_WORDS)) -> str:
    """Drop dialect function words from ``text`` (all four regions by default)."""
    dialects = tuple(sorted(dialects))
    unknown = set(dialects) - set(DIALECT_FUNCTION_WORDS)
    if unknown:
        raise KeyError(f"Unknown dialect(s): {sorted(unknown)}")
    keys = _keys(dialects)
    return " ".join(t for t in text.split() if _lookup_key(t) not in keys)


def normalize_dialect_clitic_word(word: str) -> str:
    """بيحكي -> يحكي, بنصح -> نصح, عالبحر -> البحر. Other words are returned unchanged."""
    if _ALA_AL.match(word) and not word.startswith(_ALA_EXCEPTION_PREFIXES):
        return "ال" + word[3:]
    if word.startswith("بال"):  # the preposition bi- + al-, handled by the light stemmer instead
        return word
    if len(word) >= 4 and _IMPERFECT_B.match(word) and _lookup_key(word) not in _b_exception_keys():
        return word[1:]
    return word


def normalize_dialect_clitics(text: str) -> str:
    """Apply :func:`normalize_dialect_clitic_word` to every token."""
    return " ".join(normalize_dialect_clitic_word(t) for t in text.split())
