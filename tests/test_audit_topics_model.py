import pytest

from arapreplab.core.audit import audit_dataset
from arapreplab.core.final_model import FinalModel, train_final
from arapreplab.core.models import MODELS, build_pipeline, register_model
from arapreplab.core.pipeline import PreprocessConfig
from arapreplab.core.seed import set_global_seed
from arapreplab.core.topics import fit_topics


def test_audit_flags():
    texts = ["أحمد ممتاز", "احمد ممتاز", "احمد ممتاز", "ktir 7elo", "سيء", "", "hello world"]
    labels = ["p", "p", "n", "p", "n", "p", "p"]
    a = audit_dataset(texts, labels)
    assert a.n_rows == 7 and a.n_empty == 1
    assert a.exact_duplicates == 1 and a.normalized_duplicates == 2
    assert a.conflicting_duplicates == 1
    assert a.arabizi_rows == 1 and a.latin_only_rows == 2
    assert a.class_counts == {"p": 5, "n": 2}
    assert a.majority_accuracy == pytest.approx(5 / 7)
    joined = " ".join(a.warnings)
    assert "different labels" in joined and "empty" in joined and "Arabizi" in joined
    assert a.to_dict()["n_rows"] == 7


def test_audit_without_labels_and_mismatch():
    a = audit_dataset(["نص عربي"] * 3)
    assert a.class_counts == {} and a.normalized_duplicates == 2
    with pytest.raises(ValueError):
        audit_dataset(["a"], ["x", "y"])
    assert any("Imbalanced" in w for w in audit_dataset(["نص"] * 10, ["a"] * 9 + ["b"]).warnings)
    assert any("Less than half" in w for w in audit_dataset(["hello there"] * 3).warnings)


@pytest.mark.parametrize("method", ["nmf", "lda"])
def test_topics(small_data, method):
    texts, _ = small_data
    res = fit_topics(texts, PreprocessConfig(steps=("normalize_alef",)), n_topics=3, method=method, n_top_words=5)
    assert len(res.topics) == 3 and all(len(t.words) == 5 for t in res.topics)
    assert sum(t.n_docs for t in res.topics) == len(texts)
    assert "doc_topics" not in res.to_dict()


def test_topics_errors(small_data):
    texts, _ = small_data
    with pytest.raises(ValueError):
        fit_topics(texts, method="pca")
    with pytest.raises(ValueError):
        fit_topics(["", " "], n_topics=2)


def test_final_model_roundtrip(small_data, tmp_path):
    set_global_seed(3)
    texts, labels = small_data
    fm = train_final(texts, labels, PreprocessConfig(steps=("normalize_alef", "remove_punctuation")))
    preds = fm.predict(["الخدمة ممتازة والمكان نظيف", "الأكل بارد والخدمة بطيئة"])
    assert preds == ["pos", "neg"]
    loaded = FinalModel.load(fm.save(tmp_path / "m.joblib"))
    assert loaded.predict(["الخدمة ممتازة"]) == fm.predict(["الخدمة ممتازة"])
    assert loaded.config == fm.config


def test_model_registry():
    with pytest.raises(KeyError):
        build_pipeline("xgboost")
    with pytest.raises(KeyError):
        build_pipeline("svm", "bert")
    from sklearn.linear_model import RidgeClassifier
    register_model("ridge", lambda seed: RidgeClassifier(), "Ridge")
    assert "ridge" in MODELS
    assert build_pipeline("ridge").steps[1][0] == "clf"


def test_topics_leave_out_negation_words():
    texts = ["ما حلو الاكل", "لا الاكل طيب", "مش حلو الجو", "الجو حار اليوم", "الجو بارد مش حلو"] * 6
    result = fit_topics(texts, PreprocessConfig(negation=True), 2, "nmf", seed=42)
    words = {w for t in result.topics for w in t.words}
    assert not words & {"ما", "لا", "مش"}
    assert not any(w.startswith("NEG_") for w in words)

