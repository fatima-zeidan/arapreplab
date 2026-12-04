"""Arabic text normalization steps.

Every step is a pure function ``str -> str`` registered in :data:`STEPS`.
Steps are always applied in the fixed canonical order of :data:`STEP_ORDER`
so that the same configuration always produces the same text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, List

from .dialect import normalize_dialect_clitics, remove_dialect_function_words

# Harakat (fatha ... sukun), dagger alef, and Quranic annotation marks.
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "ـ"
_ALEF_VARIANTS = re.compile(r"[\u0622\u0623\u0625\u0671]")  # آ أ إ ٱ -> ا
_URL = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_MENTION = re.compile(r"@\w+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_HTML = re.compile(r"<[^>]+>")
_HASHTAG = re.compile(r"#(\w+)")
_REPEATS = re.compile(r"([^\W\d_])\1{2,}")  # letters only, so 2000 stays 2000
# Latin + Arabic punctuation and common symbols (keeps letters and digits).
_PUNCT = re.compile(r"[!-/:-@\[-`{-~\u060C\u061B\u061F\u066A-\u066D\u06D4\u00AB\u00BB\u2026\u2018-\u201F]")
_DIGITS = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]")
_SPACES = re.compile(r"\s+")


def collapse_spaces(text: str) -> str:
    """Collapse runs of whitespace and strip the ends."""
    return _SPACES.sub(" ", text).strip()


def remove_noise(text: str) -> str:
    """Remove URLs, e-mails, @mentions and HTML tags; keep hashtag words.

    #نادين_نسيب_نجيم becomes نادين نسيب نجيم, so the words count like any others.
    """
    text = _HTML.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _HASHTAG.sub(lambda m: " " + m.group(1).replace("_", " ") + " ", text)
    return collapse_spaces(text.replace("#", " "))


def remove_diacritics(text: str) -> str:
    """Remove harakat/tashkeel: مُمْتَاز -> ممتاز."""
    return _DIACRITICS.sub("", text)


def remove_tatweel(text: str) -> str:
    """Remove the kashida/tatweel stretching character: جمـــيل -> جميل."""
    return text.replace(_TATWEEL, "")


def normalize_alef(text: str) -> str:
    """Unify alef forms: أ إ آ ٱ -> ا."""
    return _ALEF_VARIANTS.sub("ا", text)


def normalize_ya(text: str) -> str:
    """Replace alef maqsura with ya: على -> علي."""
    return text.replace("ى", "ي")


def normalize_ta_marbuta(text: str) -> str:
    """Replace ta marbuta with ha: مدرسة -> مدرسه."""
    return text.replace("ة", "ه")


def normalize_hamza(text: str) -> str:
    """Replace hamza carriers: ؤ -> و, ئ -> ي."""
    return text.replace("ؤ", "و").replace("ئ", "ي")


def reduce_repeats(text: str) -> str:
    """Shorten letters repeated 3+ times (elongation): جمييييل -> جميل. Digits are left alone."""
    return _REPEATS.sub(r"\1", text)


def remove_punctuation(text: str) -> str:
    """Remove Latin and Arabic punctuation (، ؛ ؟ ...)."""
    return collapse_spaces(_PUNCT.sub(" ", text))


def remove_digits(text: str) -> str:
    """Remove Western and Arabic-Indic digits."""
    return collapse_spaces(_DIGITS.sub(" ", text))


@dataclass(frozen=True)
class Step:
    """A named, documented preprocessing step."""

    key: str
    label_en: str
    label_ar: str
    func: Callable[[str], str]
    example: str = ""

    def __call__(self, text: str) -> str:
        return self.func(text)


STEPS: Dict[str, Step] = {
    s.key: s
    for s in [
        Step("remove_noise", "Remove URLs, mentions, HTML", "إزالة الروابط والإشارات", remove_noise,
             "@user شوفوا https://x.com -> شوفوا"),
        Step("remove_diacritics", "Remove diacritics", "إزالة التشكيل", remove_diacritics, "مُمْتَاز -> ممتاز"),
        Step("remove_tatweel", "Remove tatweel", "إزالة التطويل", remove_tatweel, "جمـــيل -> جميل"),
        Step("normalize_alef", "Unify alef forms", "توحيد الألف", normalize_alef, "أحمد -> احمد"),
        Step("normalize_ya", "Alef maqsura to ya", "الألف المقصورة إلى ياء", normalize_ya, "على -> علي"),
        Step("normalize_ta_marbuta", "Ta marbuta to ha", "التاء المربوطة إلى هاء", normalize_ta_marbuta,
             "مدرسة -> مدرسه"),
        Step("normalize_hamza", "Unify hamza carriers", "توحيد الهمزة", normalize_hamza, "مسؤول -> مسوول"),
        Step("reduce_repeats", "Shorten repeated letters", "تقليص الحروف المكررة", reduce_repeats,
             "جمييييل -> جميل"),
        Step("remove_punctuation", "Remove punctuation", "إزالة علامات الترقيم", remove_punctuation,
             "رائع!!! -> رائع"),
        Step("remove_digits", "Remove digits", "إزالة الأرقام", remove_digits, "٥ نجوم -> نجوم"),
        Step("normalize_dialect_clitics", "Dialect: b- verb prefix, 3al- contraction", "اللهجة: بـ الأفعال و عالـ",
             normalize_dialect_clitics, "بيحكي عالبحر -> يحكي البحر"),
        Step("remove_dialect_function_words", "Dialect: drop function words", "اللهجة: حذف الكلمات الوظيفية",
             remove_dialect_function_words, "شو هيك الأكل -> الأكل"),
    ]
}

#: Canonical order in which enabled steps are applied.
STEP_ORDER: List[str] = list(STEPS.keys())


def apply_steps(text: str, keys: List[str]) -> str:
    """Apply the enabled step ``keys`` to ``text`` in canonical order."""
    enabled = set(keys)
    unknown = enabled - set(STEPS)
    if unknown:
        raise KeyError(f"Unknown preprocessing step(s): {sorted(unknown)}")
    for key in STEP_ORDER:
        if key in enabled:
            text = STEPS[key](text)
    return collapse_spaces(text)
