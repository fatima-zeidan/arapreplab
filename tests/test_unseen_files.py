"""Files laid out differently from the example datasets."""
import pandas as pd
import pytest

from arapreplab.core import ExperimentSettings, audit_dataset, clean_labels, run_experiment, train_final
from arapreplab.core import PreprocessConfig
from arapreplab.io import load_table


def test_labels_typed_by_hand_are_merged():
    labels, changed = clean_labels(["positive", " positive ", "Positive", "negative", "negative  ", "NEGATIVE"])
    assert labels == ["positive"] * 3 + ["negative"] * 3
    assert changed == {" positive ": "positive", "Positive": "positive", "negative  ": "negative",
                       "NEGATIVE": "negative"}
    assert clean_labels([1, 0, 2])[0] == ["1", "0", "2"]
    a = audit_dataset(["نص"] * 6, ["pos", "pos ", "Pos", "neg", "neg", "neg"])
    assert a.class_counts == {"pos": 3, "neg": 3}
    assert any("merged" in w for w in a.warnings)


def test_messy_labels_give_the_right_classes_everywhere(small_data):
    texts, labels = small_data
    messy = [lab if i % 3 else f" {lab.upper()} " for i, lab in enumerate(labels)]
    r = run_experiment(texts, messy, ExperimentSettings(factors=("normalize_alef",), stemmers=("none",), n_repeats=1))
    assert set(r.class_counts) == {"pos", "neg"}
    fm = train_final(texts, messy, PreprocessConfig())
    assert set(fm.predict(texts[:10])) <= {"pos", "neg"}


def test_small_class_message_names_the_class(small_data):
    texts, labels = small_data
    labels = list(labels)
    labels[0] = labels[1] = labels[2] = "rare"
    with pytest.raises(ValueError, match="'rare' \\(3 texts\\).*fewer folds"):
        run_experiment(texts, labels, ExperimentSettings(n_repeats=1))
    assert any("fewer than 5" in w for w in audit_dataset(texts, labels).warnings)
    with pytest.raises(ValueError, match="only one class"):
        run_experiment(texts, ["x"] * len(texts), ExperimentSettings(n_repeats=1))


@pytest.mark.parametrize("sep,encoding,name", [(";", "utf-8", "semi.csv"), ("\t", "utf-16", "unicode.txt"),
                                               ("\t", "utf-8-sig", "tabs.txt"), (",", "cp1256", "old.csv")])
def test_separators_and_encodings(tmp_path, sep, encoding, name):
    df = pd.DataFrame({"التعليق": ["الأكل لذيذ، والخدمة ممتازة", "سيء جدا; لن أعود"] * 5, "label": ["p", "n"] * 5})
    path = tmp_path / name
    df.to_csv(path, sep=sep, index=False, encoding=encoding)
    out = load_table(path)
    assert list(out.columns) == ["التعليق", "label"]
    assert out.iloc[0, 0] == "الأكل لذيذ، والخدمة ممتازة"


def test_unreadable_file_gets_a_plain_message(tmp_path):
    path = tmp_path / "broken.csv"
    path.write_text('a,b\n"x,1\n"y",2,3,4\n', encoding="utf-8")
    try:
        load_table(path)
    except ValueError as exc:
        assert "Save it as CSV (UTF-8) or Excel" in str(exc)


def test_whole_number_labels_match_their_float_form():
    assert clean_labels([1.0, 0.0, 1, 0])[0] == ["1", "0", "1", "0"]
    import numpy as np
    assert clean_labels(list(np.array([1, 0])) + [1.0])[0] == ["1", "0", "1"]
    assert clean_labels([0.5, "0.5"])[0] == ["0.5", "0.5"]


def test_audit_of_no_rows_does_not_crash():
    a = audit_dataset([], [])
    assert a.n_rows == 0 and a.class_counts == {}


def test_cleaning_that_removes_every_word_gets_a_plain_message():
    from arapreplab.core import check_model
    texts, labels = ["123", "456"] * 20, ["p", "n"] * 20
    cfg = PreprocessConfig(steps=("remove_digits",))
    with pytest.raises(ValueError, match="removes every word"):
        train_final(texts, labels, cfg)
    with pytest.raises(ValueError, match="removes every word"):
        check_model(texts, labels, cfg)
