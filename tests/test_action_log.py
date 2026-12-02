import json
import subprocess
import sys

import pandas as pd
import pytest

from arapreplab.core import ExperimentSettings, PreprocessConfig, run_experiment, train_final
from arapreplab.io import ActionLog


def _session(tmp_path, small_data):
    texts, labels = small_data
    data = tmp_path / "data.csv"
    pd.DataFrame({"text": texts, "label": labels}).to_csv(data, index=False)
    settings = ExperimentSettings(factors=("normalize_alef", "remove_punctuation"), n_repeats=2, seed=7)
    log = ActionLog()
    log.start(str(data), "text", "label")
    log.add("cleaning", config=PreprocessConfig(steps=("normalize_alef",)).to_dict())
    log.add("experiment", settings=settings.to_dict())
    result = run_experiment(texts, labels, settings)
    log.add("use_best", config=result.best.config.to_dict())
    log.add("topics", n_topics=2, method="nmf", seed=7)
    log.add("train", model="svm", features="word_1_2", seed=7)
    log.add("predict", texts=["الأكل لذيذ", "الخدمة بطيئة"])
    log.add("check", model="svm", features="word_1_2", seed=7)
    log.add("export_clean", path=str(tmp_path / "clean.csv"), text_column="text")
    log.add("save_model", path=str(tmp_path / "model.joblib"))
    return log, result


def test_script_replays_the_session(tmp_path, small_data):
    log, result = _session(tmp_path, small_data)
    script = log.to_script(tmp_path / "session.py")
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, encoding="utf-8",
                         cwd=tmp_path, check=True)
    assert f"{result.best.mean('f1_macro'):.4f}" in out.stdout
    fm = train_final(*small_data, result.best.config, seed=7)
    for label in fm.predict(["الأكل لذيذ", "الخدمة بطيئة"]):
        assert label in out.stdout
    assert (tmp_path / "clean.csv").exists() and (tmp_path / "model.joblib").exists()
    assert "true \\ predicted" in out.stdout


def test_notebook_has_one_code_cell_per_action(tmp_path, small_data):
    log, _ = _session(tmp_path, small_data)
    nb = json.loads(log.to_notebook(tmp_path / "s.ipynb").read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert nb["nbformat"] == 4
    assert len(code) == len(log.actions) + 1  # plus the imports cell
    assert "run_experiment" in "".join(sum((c["source"] for c in code), []))


def test_log_round_trip_and_rules(small_data):
    log = ActionLog()
    with pytest.raises(ValueError):
        log.add("train", model="svm", features="word_1_2", seed=1)
    with pytest.raises(ValueError):
        log.blocks()
    log.start("d.csv", "t", "l", PreprocessConfig(stemmer="light").to_dict())
    assert [a.kind for a in log.actions] == ["load", "cleaning"]
    log.add("cleaning", config=PreprocessConfig().to_dict())
    assert [a.kind for a in log.actions] == ["load", "cleaning"]  # second choice replaces the first
    with pytest.raises(ValueError):
        log.add("dance")
    again = ActionLog.from_list(log.to_list())
    assert again.to_list() == log.to_list()
    log.start("other.csv", "t", "l", PreprocessConfig().to_dict())
    assert len(log.actions) == 1


def test_bert_step_is_written_as_code():
    log = ActionLog()
    log.start("d.csv", "t", "l")
    log.add("transformer", model="arabert", config=PreprocessConfig().to_dict(),
            settings=ExperimentSettings().to_dict(), max_length=128, offline=True)
    code = "\n".join(c for _, c in log.blocks())
    assert "compare_with_transformer(texts, labels, 'arabert'" in code
    compile(code, "session.py", "exec")


def test_auto_step_replays(tmp_path, small_data):
    texts, labels = small_data
    data = tmp_path / "data.csv"
    pd.DataFrame({"text": texts, "label": labels}).to_csv(data, index=False)
    settings = ExperimentSettings(factors=("normalize_alef",), stemmers=("none",), n_repeats=1, seed=3)
    log = ActionLog()
    log.start(str(data), "text", "label")
    log.add("auto", settings=settings.to_dict(), n_topics=2)
    log.add("predict", texts=["الأكل لذيذ"])
    script = log.to_script(tmp_path / "s.py")
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, encoding="utf-8",
                         cwd=tmp_path, check=True)
    assert "Recommended cleaning:" in out.stdout and "<- الأكل لذيذ" in out.stdout
