"""The experiment must flag a step that really matters, and leave the others alone."""
import random

from arapreplab.core import ExperimentSettings, run_experiment

LETTERS = "بتثجحخدذرزسشصضطظعغفقكلمنهوي"
CONTEXT = ["المطعم", "الخدمة", "الاكل", "المكان", "اليوم", "هنا", "كان", "جدا"]


def _verdicts(texts, labels, factors):
    r = run_experiment(texts, labels, ExperimentSettings(factors=factors, stemmers=("none",), n_repeats=2, seed=1))
    return {e.factor: e.verdict for e in r.effects}


def test_unifying_alef_helps_when_spellings_vary():
    # many rare words, each written with a random alef form, so the same word looks like four words
    rng = random.Random(0)
    pos = ["ا" + "".join(rng.choice(LETTERS) for _ in range(3)) for _ in range(40)]
    neg = ["ا" + "".join(rng.choice(LETTERS) for _ in range(3)) for _ in range(40)]
    texts, labels = [], []
    for i in range(240):
        word = rng.choice(pos if i % 2 else neg)
        words = [rng.choice("أإآا") + word[1:]] + rng.sample(CONTEXT, 3)
        rng.shuffle(words)
        texts.append(" ".join(words))
        labels.append("pos" if i % 2 else "neg")
    v = _verdicts(texts, labels, ("normalize_alef", "remove_digits", "remove_tatweel"))
    assert v == {"normalize_alef": "helps", "remove_digits": "no clear effect", "remove_tatweel": "no clear effect"}


def test_removing_digits_hurts_when_digits_carry_the_label():
    # the star rating is the only clue in half of the texts
    rng = random.Random(0)
    texts, labels = [], []
    for i in range(300):
        good = i % 2 == 1
        words = rng.sample(CONTEXT, 3) + (["٥ نجوم"] if good else ["١ نجوم"])
        if rng.random() < 0.5:
            words.append(rng.choice(["ممتاز", "رائع"] if good else ["سيء", "بارد"]))
        texts.append(" ".join(words))
        labels.append("pos" if good else "neg")
    v = _verdicts(texts, labels, ("remove_digits", "normalize_alef", "remove_tatweel"))
    assert v["remove_digits"] == "hurts"
    assert v["normalize_alef"] == v["remove_tatweel"] == "no clear effect"
