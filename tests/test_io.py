import json
import subprocess
import sys

import pandas as pd
import pytest

from arapreplab.core.experiment import ExperimentSettings, run_experiment
from arapreplab.io import (build_report, environment_info, export_script, load_table, save_table, suggest_label_column,
                     suggest_text_column, write_capsule, write_json)

ROWS = {"id": [1, 2, 3, 4], "review": ["الأكل لذيذ جداً", "الخدمة بطيئة", "ممتاز", "سيء"],
        "label": ["pos", "neg", "pos", "neg"]}


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1256"])
def test_load_csv_encodings(tmp_path, encoding):
    p = tmp_path / "d.csv"
    pd.DataFrame(ROWS).to_csv(p, index=False, encoding=encoding)
    df = load_table(p)
    assert df["review"].tolist() == ROWS["review"]


def test_bom_does_not_leak_into_first_column(tmp_path):
    p = tmp_path / "bom.csv"
    pd.DataFrame({"tweet": ["نص"], "label": ["a"]}).to_csv(p, index=False, encoding="utf-8-sig")
    assert list(load_table(p).columns) == ["tweet", "label"]


def test_load_tsv_xlsx_and_save(tmp_path):
    df = pd.DataFrame(ROWS)
    df.to_csv(tmp_path / "d.tsv", sep="\t", index=False)
    assert load_table(tmp_path / "d.tsv").shape == (4, 3)
    save_table(df, tmp_path / "d.xlsx")
    assert load_table(tmp_path / "d.xlsx")["label"].tolist() == ROWS["label"]
    out = save_table(df, tmp_path / "o.csv")
    assert out.read_bytes().startswith(b"\xef\xbb\xbf")  # BOM for Excel
    with pytest.raises(FileNotFoundError):
        load_table(tmp_path / "missing.csv")


def test_suggest_columns():
    df = pd.DataFrame(ROWS)
    t = suggest_text_column(df)
    assert t == "review"
    assert suggest_label_column(df, t) == "label"
    assert suggest_label_column(pd.DataFrame({"x": [1, 2, 3]}), None) is None


def test_reports_and_script(tmp_path, small_data):
    texts, labels = small_data
    data = tmp_path / "data.csv"
    pd.DataFrame({"text": texts, "y": labels}).to_csv(data, index=False)
    s = ExperimentSettings(factors=("normalize_alef",), stemmers=("none",), n_splits=3, n_repeats=1)
    r = run_experiment(texts, labels, s)
    rep = build_report(r, {"file": "data.csv"}, {"n_rows": len(texts)})
    p = write_json(rep, tmp_path / "r.json")
    loaded = json.loads(p.read_text(encoding="utf-8"))
    assert loaded["tool"] == "AraPrepLab" and loaded["experiment"]["settings"]["seed"] == 42
    assert "packages" in environment_info()

    script = export_script(s, str(data), "text", "y", tmp_path / "rerun.py", r.best.config)
    out = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "Best:" in out.stdout
    assert (tmp_path / "arapreplab_report_rerun.json").exists()


def test_capsule(tmp_path):
    folder = write_capsule(tmp_path / "cap", ExperimentSettings(), include_freeze=False)
    info = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    assert info["settings"]["design"] == "screening"
    write_capsule(tmp_path / "cap2", include_freeze=True)
    assert (tmp_path / "cap2" / "requirements-freeze.txt").exists()
