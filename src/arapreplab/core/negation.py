"""Negation marking.

A bag-of-words model reads "مش طيب" (not good) as the word "طيب" (good) plus a
word that tells it little. Marking the words that follow a negation turns
them into different features: "مش طيب" becomes "مش NEG_طيب", so the model can
learn that "NEG_طيب" points the other way.

This is the classic approach of Das and Chen (2001) and Pang, Lee and
Vaithyanathan (2002), adapted to Arabic negation words in MSA and the main
dialects. The scope is the next two words. On our test sentences a scope of
two words got more negated sentences right than one or three, with no change
in the cross-validated score.

Known gaps: "ما" also starts exclamations (ما أجمل = how beautiful); negation
written joined to the verb (مابنصح) is not split; and when small words such as
بس (but) have already been removed, the two words can reach past the end of
the negated phrase. The experiment measures whether the step helps on a given
dataset, so these cases show up in the results instead of being assumed away.
"""
from __future__ import annotations

from .dialect import _lookup_key

MARK = "NEG_"

#: MSA and dialect negation words. ماشي is left out on purpose: in Egyptian it means "okay".
NEGATIONS = frozenset(
    "ما مش مو مب مفيش مافي مافيش ماكانش مانيش لا ولا لم لن ليس لست ليست ليسوا".split()
)
_NEG_KEYS = frozenset(_lookup_key(w) for w in NEGATIONS)


def is_negation(token: str) -> bool:
    """True if the token is a negation word, whatever its alef or hamza spelling."""
    return _lookup_key(token) in _NEG_KEYS


def mark_negation(text: str, scope: int = 2) -> str:
    """Prefix the ``scope`` words after each negation word with ``NEG_``."""
    out = []
    left = 0
    for token in text.split():
        if is_negation(token):
            out.append(token)
            left = scope
        elif left:
            out.append(token if token.startswith(MARK) else MARK + token)
            left -= 1
        else:
            out.append(token)
    return " ".join(out)
