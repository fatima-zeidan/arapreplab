"""A small, reviewable list of Modern Standard Arabic stopwords.

68 of the 83 words come from the Arabic-Stopwords list by Taha Zerrouki (PyPI package Arabic-Stopwords).
Most of the rest are the same words written without hamza (اذا، الى، ان، انا، او، اي), as people often type
them online, plus a few forms of كان and the vocative يا.

Negations such as "ما", "مش", "لا" and "ليس" are left out on purpose. Published lists, Zerrouki's included,
remove them, but removing them flips the meaning of a sentence.

Dialect function words live in :mod:`arapreplab.core.dialect`.
"""
from __future__ import annotations

from typing import FrozenSet, Iterable

ARABIC_STOPWORDS: FrozenSet[str] = frozenset(
    """
    في من إلى الى على عن مع هذا هذه ذلك تلك هناك هنا الذي التي الذين اللذين اللتين
    و او أو ثم بل حتى إذا اذا إن ان أن كان كانت يكون تكون كل بعض قد لقد ف ب ل ك
    هو هي هم هن انا أنا نحن انت أنت انتم أنتم انتي أنتي عند عندما لدى بين حول خلال
    أي اي ايضا أيضا كما مثل منذ بعد قبل فوق تحت عليه عليها فيه فيها منه منها له لها
    لهم به بها يا
    """.split()
)


def remove_stopwords(text: str, stopwords: Iterable[str] = ARABIC_STOPWORDS) -> str:
    """Drop stopword tokens from whitespace-tokenized ``text``.

    A stopword with "and" joined to it is dropped too ("وهذه", "وفي"), since Arabic writes و as part of the
    next word. Negations are not in the list, so "ولا" and "وما" stay.
    """
    stop = stopwords if isinstance(stopwords, (set, frozenset)) else frozenset(stopwords)
    return " ".join(t for t in text.split()
                    if t not in stop and not (len(t) > 2 and t[0] == "و" and t[1:] in stop))
