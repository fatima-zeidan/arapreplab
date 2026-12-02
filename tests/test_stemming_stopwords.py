import pytest

from arapreplab.core.stemming import isri_stem_word, light_stem_word, stem_text
from arapreplab.core.stopwords import ARABIC_STOPWORDS, remove_stopwords


@pytest.mark.parametrize(
    "word, expected",
    [
        ("والكتاب", "كتاب"),
        ("بالمدرسة", "مدرس"),
        ("المعلمون", "معلم"),
        ("كتابها", "كتاب"),
        ("وطن", "وطن"),  # too short to strip the leading waw
        ("ال", "ال"),
    ],
)
def test_light_stemmer(word, expected):
    assert light_stem_word(word) == expected


def test_isri_root():
    assert isri_stem_word("المكتبة") == "كتب"
    assert isri_stem_word("hello") == "hello"


def test_stem_text_levels():
    text = "المعلمون في المدرسة"
    assert stem_text(text, "none") == text
    assert stem_text(text, "light").split()[0] == "معلم"
    assert len(stem_text(text, "isri").split()) == 3
    with pytest.raises(KeyError):
        stem_text(text, "porter")


def test_stopwords_keep_negations():
    for neg in ("ما", "مش", "لا", "ليس"):
        assert neg not in ARABIC_STOPWORDS
    assert remove_stopwords("الأكل في المطعم مش طيب") == "الأكل المطعم مش طيب"
    assert remove_stopwords("هو هنا", ["هو"]) == "هنا"


def test_stemmers_keep_negation_words():
    from arapreplab.core.negation import NEGATIONS
    for word in NEGATIONS:
        for stemmer in ("light", "isri"):
            assert stem_text(word, stemmer) == word
    assert stem_text("مفيش اكل", "isri").split()[0] == "مفيش"


def test_light10_goes_through_the_suffixes_once():
    # Larkey et al.: each suffix in the list is tried once, in order, so stacked suffixes are not all removed
    from arapreplab.core.stemming import light_stem_word
    assert light_stem_word("خدماته") == "خدمات"
    assert light_stem_word("لباني") == "لبان"
    assert light_stem_word("والمعلمون") == "معلم"
    assert light_stem_word("ولد") == "ولد"  # و is only removed if 3 or more letters remain
