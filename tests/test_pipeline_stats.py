import numpy as np
import pytest
from scipy import stats

from arapreplab.core.normalize import STEP_ORDER
from arapreplab.core.pipeline import STOPWORDS_KEY, PreprocessConfig, full_config
from arapreplab.core.stats import corrected_resampled_ttest, holm_correction


def test_config_is_canonical_and_hashable():
    a = PreprocessConfig(steps=("normalize_ya", "normalize_alef"))
    b = PreprocessConfig(steps=("normalize_alef", "normalize_ya"))
    assert a == b and hash(a) == hash(b)
    assert a.steps == ("normalize_alef", "normalize_ya")
    assert len({a, b}) == 1


def test_config_validation():
    with pytest.raises(ValueError):
        PreprocessConfig(steps=("nope",))
    with pytest.raises(ValueError):
        PreprocessConfig(stemmer="porter")


def test_config_roundtrip_and_labels():
    cfg = PreprocessConfig(steps=("remove_diacritics",), stopwords=True, stemmer="light")
    assert PreprocessConfig.from_dict(cfg.to_dict()) == cfg
    assert "light stemming" in cfg.label()
    assert PreprocessConfig().label().startswith("Raw")
    assert PreprocessConfig().key == "raw"
    f = cfg.factors()
    assert f["remove_diacritics"] is True and f[STOPWORDS_KEY] is True and f["stemmer"] == "light"


def test_stopwords_follow_normalization():
    # "على" becomes "علي" after normalize_ya; the stopword list must be normalized too
    cfg = PreprocessConfig(steps=("normalize_ya",), stopwords=True)
    assert cfg.apply("على الطاولة") == "الطاولة"
    assert cfg.transform(["في البيت", None]) == ["البيت", ""]


def test_full_config():
    cfg = full_config(stemmer="isri")
    assert cfg.stopwords and cfg.stemmer == "isri" and cfg.steps == tuple(STEP_ORDER)


def test_ttest_matches_paired_t_without_correction():
    rng = np.random.default_rng(0)
    d = rng.normal(0.01, 0.02, size=10)
    res = corrected_resampled_ttest(d, n_train=10**9, n_test=1)
    ref = stats.ttest_1samp(d, 0.0)
    assert res.p_value == pytest.approx(ref.pvalue, rel=1e-4)
    assert res.ci_low < res.mean_diff < res.ci_high


def test_ttest_correction_is_more_conservative():
    d = np.array([0.02, 0.01, 0.03, 0.02, 0.015, 0.025, 0.01, 0.02, 0.03, 0.02])
    naive = corrected_resampled_ttest(d, n_train=10**9, n_test=1).p_value
    corrected = corrected_resampled_ttest(d, n_train=80, n_test=20).p_value
    assert corrected > naive


def test_ttest_degenerate_cases():
    assert corrected_resampled_ttest([0, 0, 0], 8, 2).p_value == 1.0
    assert corrected_resampled_ttest([0.1, 0.1, 0.1], 8, 2).p_value == 0.0
    with pytest.raises(ValueError):
        corrected_resampled_ttest([0.1], 8, 2)


def test_holm():
    assert holm_correction([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_correction([]) == []
    assert holm_correction([0.5, 0.9]) == pytest.approx([1.0, 1.0])
