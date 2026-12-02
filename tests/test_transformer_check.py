import numpy as np
import pytest

from arapreplab.core import ExperimentSettings, PreprocessConfig, check_model
from arapreplab.core import transformer as tr


def test_check_model_counts_every_text(small_data):
    texts, labels = small_data
    c = check_model(texts, labels, PreprocessConfig(steps=("normalize_alef",)), seed=3)
    assert sum(map(sum, c.matrix)) == len(texts)
    assert len(c.mistakes) == len(texts) - sum(c.matrix[i][i] for i in range(len(c.classes)))
    assert c.classes == ["neg", "pos"]
    assert "true" in c.table() and c.to_dict()["n_mistakes"] == len(c.mistakes)
    assert all(isinstance(x, str) for m in c.mistakes for x in m)


def test_model_names_and_missing_packages(monkeypatch):
    assert tr.model_name("arabert") == "aubmindlab/bert-base-arabertv02"
    assert tr.model_name("some/other-model") == "some/other-model"
    monkeypatch.setattr(tr, "is_available", lambda: False)
    with pytest.raises(ImportError, match="arapreplab\\[bert\\]"):
        tr.embed_texts(["نص"], "arabert")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    texts = ["الأكل لذيذ جدا", "الخدمة بطيئة", "المكان نظيف", "تجربة سيئة", "ممتاز", "مش حلو"] * 10
    return tr.make_tiny_model(tmp_path_factory.mktemp("bert"), texts)


def test_embeddings_are_cached_and_in_order(tiny_model):
    texts = ["الأكل لذيذ", "مش حلو أبدا ولا بنصح فيه", "ممتاز"]
    a = tr.embed_texts(texts, str(tiny_model), batch_size=2, local_files_only=True)
    b = tr.embed_texts(texts, str(tiny_model), batch_size=2, local_files_only=True)
    assert a is b and a.shape == (3, 32)
    single = tr.embed_texts([texts[1]], str(tiny_model), local_files_only=True)
    assert np.allclose(single[0], a[1], atol=1e-5)


def test_compare_runs_on_the_same_folds(tiny_model, small_data):
    texts, labels = small_data
    seen = []
    r = tr.compare_with_transformer(texts, labels, str(tiny_model), PreprocessConfig(),
                                    ExperimentSettings(n_repeats=2, seed=5), local_files_only=True,
                                    progress=lambda d, t, m: seen.append((d, t)))
    assert len(r.bert_folds["f1_macro"]) == len(r.tfidf_folds["f1_macro"]) == 10
    assert seen[-1][0] == seen[-1][1]
    assert r.verdict in ("BERT is better", "TF-IDF is better", "no clear difference")
    assert set(r.to_dict()) >= {"bert_mean", "tfidf_mean", "test", "verdict"}
    with pytest.raises(tr.ExperimentCancelled):
        tr.compare_with_transformer(texts, labels, str(tiny_model), settings=ExperimentSettings(n_repeats=1),
                                    local_files_only=True, max_length=64, should_stop=lambda: True)
