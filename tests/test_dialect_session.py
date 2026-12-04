import json
import random

import pytest

from arapreplab.core.dialect import (DIALECT_FUNCTION_WORDS, PROTECTED, normalize_dialect_clitic_word,
                                     normalize_dialect_clitics, remove_dialect_function_words)
from arapreplab.core.experiment import ExperimentSettings, run_experiment
from arapreplab.core.normalize import apply_steps
from arapreplab.core.pipeline import PreprocessConfig
from arapreplab.io import Session, load_session, save_session


@pytest.mark.parametrize("word, expected", [
    ("بيحكي", "يحكي"),
    ("بنصح", "نصح"),
    ("بتروح", "تروح"),
    ("عالبحر", "البحر"),
    ("عالطاولة", "الطاولة"),
    # words that only look like the pattern
    ("بيروت", "بيروت"),
    ("بنات", "بنات"),
    ("بيت", "بيت"),
    ("بالليل", "بالليل"),
    ("عالمي", "عالمي"),
    ("عالية", "عالية"),
    ("بارد", "بارد"),
    ("باقي", "باقي"),
    ("بناء", "بناء"),
    ("بتاع", "بتاع"),
    ("بأكل", "أكل"),
])
def test_clitics(word, expected):
    assert normalize_dialect_clitic_word(word) == expected


def test_clitics_on_sentence():
    assert normalize_dialect_clitics("الأكل بيجنن عالبحر") == "الأكل يجنن البحر"


def test_function_words_keep_negations():
    assert remove_dialect_function_words("شو هيك الأكل مش طيب هلق") == "الأكل مش طيب"
    assert remove_dialect_function_words("ايه ده الأكل حلو مفيش كلام", ["egyptian"]) == "الأكل حلو مفيش كلام"
    for words in DIALECT_FUNCTION_WORDS.values():
        assert not (words & PROTECTED)
    assert "مش" in remove_dialect_function_words("مش ما مو مب")
    with pytest.raises(KeyError):
        remove_dialect_function_words("نص", ["klingon"])


def test_clitic_exceptions_match_after_normalization():
    # بيئية becomes بييية after the hamza step; it is still a noun and must not lose its first letter
    assert apply_steps("بيئية", ["normalize_hamza", "normalize_dialect_clitics"]) == "بييية"


def test_function_words_match_after_normalization():
    # after alef normalization "أديش" becomes "اديش"; it must still be removed
    assert apply_steps("أديش الحساب", ["normalize_alef", "remove_dialect_function_words"]) == "الحساب"


def test_three_classes_and_planned_comparison():
    rng = random.Random(1)
    words = {"pos": ["ممتاز", "رائع", "حلو"], "neg": ["سيء", "مقرف", "بارد"], "neu": ["عادي", "مقبول", "متوسط"]}
    texts, labels = [], []
    for i in range(90):
        lab = ["pos", "neg", "neu"][i % 3]
        texts.append(" ".join(rng.sample(words[lab], 2) + ["المطعم", "بيروت"]))
        labels.append(lab)
    s = ExperimentSettings(factors=("normalize_alef", "remove_punctuation"), stemmers=("none",),
                           n_splits=3, n_repeats=1)
    r = run_experiment(texts, labels, s)
    assert set(r.class_counts) == {"pos", "neg", "neu"}
    assert r.full_vs_baseline is not None and "label" in r.full_vs_baseline
    assert r.best_vs_baseline["selected_from"] == len(r.scores)
    assert any("Only 3 train/test rounds" in w for w in r.warnings)


def test_session_roundtrip(tmp_path):
    s = Session("data.csv", "review", "sentiment",
                PreprocessConfig(steps=("normalize_alef",), stopwords=True, stemmer="light"),
                ExperimentSettings(factors=("normalize_alef",), n_repeats=3, seed=7), seed=7)
    path = save_session(s, tmp_path / "s.json")
    back = load_session(path)
    assert back.config == s.config and back.seed == 7
    assert back.settings.n_repeats == 3 and back.settings.factors == ("normalize_alef",)
    assert back.text_column == "review"
    (tmp_path / "bad.json").write_text(json.dumps({"tool": "other"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_session(tmp_path / "bad.json")
    empty = Session.from_dict({"tool": "AraPrepLab"})
    assert empty.settings is None and empty.config == PreprocessConfig()


def test_negation_marking():
    from arapreplab.core.negation import is_negation, mark_negation
    assert mark_negation("الأكل مش طيب") == "الأكل مش NEG_طيب"
    assert mark_negation("ما نصح ابد") == "ما NEG_نصح NEG_ابد"
    assert mark_negation("لم يعجبني الفيلم ابدا", scope=1) == "لم NEG_يعجبني الفيلم ابدا"
    # a second negation restarts the scope, and a word is never tagged twice
    assert mark_negation("مش طيب ولا حلو") == "مش NEG_طيب ولا NEG_حلو"
    assert mark_negation("مش NEG_طيب") == "مش NEG_طيب"
    # ماشي means "okay" in Egyptian, so it is not a negation
    assert not is_negation("ماشي") and is_negation("ليس") and is_negation("ليست")
    assert mark_negation("") == ""


def test_negation_runs_after_stemming():
    cfg = PreprocessConfig(steps=("normalize_dialect_clitics",), stemmer="isri", negation=True)
    out = cfg.apply("ما بنصح فيه")
    assert out.split()[0] == "ما" and out.split()[1].startswith("NEG_")
    assert "mark negation" in cfg.label() and cfg.key.endswith("negation")
    assert PreprocessConfig.from_dict(cfg.to_dict()) == cfg
    assert cfg.factors()["mark_negation"] is True


def test_negation_is_an_experiment_factor():
    from arapreplab.core.experiment import generate_configs
    from arapreplab.core.pipeline import NEGATION_KEY
    s = ExperimentSettings(factors=("normalize_alef", NEGATION_KEY), stemmers=("none",), n_splits=3, n_repeats=1)
    cfgs = generate_configs(s)
    assert any(c.negation for c in cfgs) and any(not c.negation for c in cfgs)
    texts = ["الأكل مش طيب", "الأكل طيب", "الخدمة مش ممتازة", "الخدمة ممتازة"] * 15
    labels = ["neg", "pos", "neg", "pos"] * 15
    r = run_experiment(texts, labels, s)
    assert any(e.factor == NEGATION_KEY for e in r.effects)
    assert r.full_vs_baseline is not None
