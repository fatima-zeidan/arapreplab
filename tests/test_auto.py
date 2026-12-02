import random
from types import SimpleNamespace

import pytest

from arapreplab.core import ExperimentSettings, PreprocessConfig, auto_analysis
from arapreplab.core.auto import recommend
from arapreplab.core.experiment import Effect


def _result(effects, full_p=0.5, full_diff=0.0, factors=("normalize_alef", "remove_digits")):
    settings = ExperimentSettings(factors=factors)
    return SimpleNamespace(settings=settings, effects=effects,
                           full_vs_baseline={"p_value": full_p, "mean_diff": full_diff})


def _effect(factor, level="on", diff=0.02, verdict="helps"):
    return Effect(factor, level, diff, diff - 0.01, diff + 0.01, 0.001, 0.01, 6, verdict)


def test_recommend_keeps_only_clear_helps_and_the_best_stemmer():
    effects = [_effect("normalize_alef"), _effect("stemmer", "light", 0.01), _effect("stemmer", "isri", 0.03),
               _effect("remove_digits", diff=-0.02, verdict="hurts"), _effect("remove_stopwords"),
               _effect("remove_tatweel", verdict="no clear effect")]
    cfg, why = recommend(_result(effects))
    assert cfg == PreprocessConfig(steps=("normalize_alef",), stopwords=True, stemmer="isri")
    assert "clearly help" in why and "light" not in why.lower()


def test_recommend_falls_back_to_all_steps_or_raw():
    none = [_effect("normalize_alef", verdict="no clear effect")]
    cfg, why = recommend(_result(none, full_p=0.01, full_diff=0.03))
    assert cfg == PreprocessConfig(steps=("normalize_alef", "remove_digits")) and "together" in why
    cfg, why = recommend(_result(none, full_p=0.01, full_diff=-0.03))
    assert cfg == PreprocessConfig() and "simplest" in why
    cfg, _ = recommend(_result(none, full_p=0.4, full_diff=0.03))
    assert cfg == PreprocessConfig()


def test_auto_analysis_end_to_end(small_data):
    texts, labels = small_data
    seen = []
    r = auto_analysis(texts, labels, ExperimentSettings(factors=("normalize_alef", "remove_punctuation"),
                                                        stemmers=("none", "light"), n_repeats=1),
                      n_topics=2, progress=lambda d, t, m: seen.append(d))
    assert seen[0] == 0 and seen[-1] == 100 and seen == sorted(seen)
    assert r.summary[0].startswith("Data: 80 texts in 2 classes")
    assert any(line.startswith("Recommended cleaning:") for line in r.summary)
    assert r.model.config == r.config and set(r.model.predict(texts[:5])) <= {"pos", "neg"}
    assert sum(map(sum, r.check.matrix)) == 80 and len(r.topics.topics) == 2
    assert r.to_dict()["recommended_label"] == r.config.label()


def test_auto_analysis_finds_a_real_effect():
    # random alef spellings of rare words: unifying alef forms must be recommended
    rng = random.Random(0)
    letters = "بتثجحخدذرزسشصضطظعغفقكلمنهوي"
    pos = ["ا" + "".join(rng.choice(letters) for _ in range(3)) for _ in range(40)]
    neg = ["ا" + "".join(rng.choice(letters) for _ in range(3)) for _ in range(40)]
    ctx = ["المطعم", "الخدمة", "الاكل", "المكان", "اليوم", "هنا", "كان", "جدا"]
    texts, labels = [], []
    for i in range(240):
        w = rng.choice(pos if i % 2 else neg)
        texts.append(" ".join([rng.choice("أإآا") + w[1:]] + rng.sample(ctx, 3)))
        labels.append("pos" if i % 2 else "neg")
    r = auto_analysis(texts, labels, ExperimentSettings(factors=("normalize_alef", "remove_digits"),
                                                        stemmers=("none",), n_repeats=2), n_topics=0)
    assert r.config == PreprocessConfig(steps=("normalize_alef",))
    assert r.topics is None


def test_auto_analysis_stops_early_on_tiny_classes(small_data):
    texts, labels = small_data
    labels = ["rare"] * 2 + list(labels[2:])
    with pytest.raises(ValueError, match="'rare'"):
        auto_analysis(texts, labels, ExperimentSettings(n_repeats=1))
