import json

import pytest

from arapreplab.core.experiment import (ExperimentCancelled, ExperimentSettings, generate_configs, run_experiment)
from arapreplab.core.pipeline import STOPWORDS_KEY, PreprocessConfig

FAST = dict(n_splits=3, n_repeats=1, seed=1)


def test_screening_design_size():
    s = ExperimentSettings(factors=("normalize_alef", "remove_diacritics", STOPWORDS_KEY), stemmers=("none",))
    cfgs = generate_configs(s)
    # raw, 3 singles, full, 3 leave-one-out (2-factor sets): 8 distinct
    assert len(cfgs) == 8
    assert PreprocessConfig() in cfgs
    assert len(set(cfgs)) == len(cfgs)


def test_factorial_design_size_and_limit():
    s = ExperimentSettings(factors=("normalize_alef", "remove_diacritics"), stemmers=("none", "light"),
                           design="factorial")
    assert len(generate_configs(s)) == 8
    big = ExperimentSettings(design="factorial")
    with pytest.raises(ValueError):
        generate_configs(big)


def test_settings_validation():
    with pytest.raises(ValueError):
        ExperimentSettings(factors=("bad",))
    with pytest.raises(ValueError):
        ExperimentSettings(design="random")
    with pytest.raises(ValueError):
        ExperimentSettings(metric="auc")
    s = ExperimentSettings(stemmers=("light",))
    assert s.stemmers[0] == "none"


def test_run_experiment_end_to_end(small_data):
    texts, labels = small_data
    calls = []
    s = ExperimentSettings(factors=("normalize_alef", "remove_punctuation", STOPWORDS_KEY),
                           stemmers=("none", "light"), **FAST)
    r = run_experiment(texts, labels, s, progress=lambda d, t, m: calls.append((d, t)))
    assert calls and calls[-1][0] == calls[-1][1]
    assert len(r.scores) == len(generate_configs(s))
    names = {(e.factor, e.level) for e in r.effects}
    assert ("normalize_alef", "on") in names and ("stemmer", "light") in names
    for e in r.effects:
        assert 0.0 <= e.p_value <= 1.0 and e.p_value <= e.p_holm <= 1.0
        assert e.verdict in ("helps", "hurts", "no clear effect")
        assert e.n_pairs >= 1
    assert r.best.mean("f1_macro") >= r.baseline.mean("f1_macro")
    assert r.baseline.config == PreprocessConfig()
    assert r.dummy["balanced_accuracy"] == pytest.approx(0.5)
    assert r.class_counts == {"neg": 40, "pos": 40}
    json.dumps(r.to_dict())  # serializable
    assert r.ranked()[0].mean("f1_macro") == r.best.mean("f1_macro")


def test_reproducible(small_data):
    texts, labels = small_data
    s = ExperimentSettings(factors=("normalize_alef",), stemmers=("none",), **FAST)
    a = run_experiment(texts, labels, s)
    b = run_experiment(texts, labels, s)
    assert [x.fold_scores for x in a.scores] == [x.fold_scores for x in b.scores]


def test_cancel(small_data):
    texts, labels = small_data
    with pytest.raises(ExperimentCancelled):
        run_experiment(texts, labels, ExperimentSettings(**FAST), should_stop=lambda: True)


def test_input_errors(small_data):
    texts, labels = small_data
    with pytest.raises(ValueError):
        run_experiment(texts, labels[:-1], ExperimentSettings(**FAST))
    with pytest.raises(ValueError):
        run_experiment(texts, ["a"] * len(texts), ExperimentSettings(**FAST))
    with pytest.raises(ValueError):
        run_experiment(texts[:6], ["a"] * 5 + ["b"], ExperimentSettings(**FAST))


def test_perfect_score_warning():
    texts = ["ممتاز رائع"] * 30 + ["سيء مقرف"] * 30
    labels = ["p"] * 30 + ["n"] * 30
    r = run_experiment(texts, labels, ExperimentSettings(factors=("normalize_alef",), stemmers=("none",), **FAST))
    assert any("Near-perfect" in w for w in r.warnings)


def test_other_models(small_data):
    texts, labels = small_data
    for model, feats in [("logreg", "char_2_5"), ("complement_nb", "word_1")]:
        s = ExperimentSettings(factors=("normalize_alef",), stemmers=("none",), model=model, features=feats, **FAST)
        assert run_experiment(texts, labels, s).best.mean("f1_macro") > 0.5
