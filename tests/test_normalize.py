import pytest

from arapreplab.core import normalize as n


@pytest.mark.parametrize(
    "func, raw, expected",
    [
        (n.remove_diacritics, "مُمْتَاز", "ممتاز"),
        (n.remove_tatweel, "جمـــيل", "جميل"),
        (n.normalize_alef, "أحمد إيمان آمال ٱلله", "احمد ايمان امال الله"),
        (n.normalize_ya, "على", "علي"),
        (n.normalize_ta_marbuta, "مدرسة", "مدرسه"),
        (n.normalize_hamza, "مسؤول قائد", "مسوول قايد"),
        (n.reduce_repeats, "جمييييل", "جميل"),
        (n.reduce_repeats, "مدد", "مدد"),  # doubled letters are kept
        (n.remove_punctuation, "رائع!!! ممتاز، شكراً؟", "رائع ممتاز شكراً"),
        (n.remove_digits, "٥ نجوم 10", "نجوم"),
        (n.remove_noise, "@user شوفوا https://x.com/a #بيروت", "شوفوا بيروت"),
        (n.remove_noise, "#نادين_نسيب_نجيم رائعة", "نادين نسيب نجيم رائعة"),
        (n.remove_noise, "<b>مرحبا</b> a@b.com", "مرحبا"),
    ],
)
def test_steps(func, raw, expected):
    assert n.collapse_spaces(func(raw)) == expected


def test_registry_complete():
    assert n.STEP_ORDER == list(n.STEPS)
    for step in n.STEPS.values():
        assert step.label_en and step.label_ar
        assert isinstance(step("نص"), str)


def test_apply_steps_canonical_order():
    text = "أَحْمَدُ قالَ: المطعمـــ جمييييل!!"
    a = n.apply_steps(text, ["remove_punctuation", "normalize_alef", "remove_diacritics", "remove_tatweel",
                             "reduce_repeats"])
    b = n.apply_steps(text, ["reduce_repeats", "remove_tatweel", "remove_diacritics", "normalize_alef",
                             "remove_punctuation"])
    assert a == b == "احمد قال المطعم جميل"


def test_apply_steps_empty_and_unknown():
    assert n.apply_steps("  نص   عربي ", []) == "نص عربي"
    with pytest.raises(KeyError):
        n.apply_steps("x", ["not_a_step"])


def test_step_examples_shown_in_the_app_are_true():
    from arapreplab.core import STEPS
    for step in STEPS.values():
        before, after = step.example.split(" -> ")
        assert step(before) == after, step.key


def test_normalization_matches_camel_tools():
    camel_norm = pytest.importorskip("camel_tools.utils.normalize")
    camel_dediac = pytest.importorskip("camel_tools.utils.dediac")
    from arapreplab.core.normalize import normalize_alef, normalize_ta_marbuta, normalize_ya, remove_diacritics
    texts = ["أَحْمَد ذهب إلى المَدْرَسَة", "آمال وإيمان في المستشفى", "مُمْتَاز جداً", "على الطاولة"]
    for t in texts:
        assert remove_diacritics(t) == camel_dediac.dediac_ar(t)
        assert normalize_alef(t) == camel_norm.normalize_alef_ar(t)
        assert normalize_ya(t) == camel_norm.normalize_alef_maksura_ar(t)
        assert normalize_ta_marbuta(t) == camel_norm.normalize_teh_marbuta_ar(t)
