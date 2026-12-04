"""The command line: ``arapreplab auto`` writes its files and one JSON line, and fails with a clear message."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from arapreplab.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "src" / "arapreplab" / "data" / "sample_reviews.csv"


def _last_json(out: str) -> dict:
    return json.loads(out.strip().splitlines()[-1])


def test_auto_writes_results(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code = main(["auto", str(SAMPLE), "--preset", "quick", "--topics", "0", "--out", str(tmp_path), "--quiet"])
    res = _last_json(capsys.readouterr().out)
    assert code == 0 and res["ok"]
    assert res["text_column"] == "review" and res["label_column"] == "sentiment"
    assert res["texts"] == 600
    assert 0 <= res["majority_macro_f1"] < res["macro_f1"] <= 1
    for name in ("summary.txt", "report.json", "effects.csv", "effects.png", "model.joblib"):
        assert (tmp_path / name).stat().st_size > 0
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["data"]["preset"] == "quick"
    effects = pd.read_csv(tmp_path / "effects.csv", encoding="utf-8-sig")
    assert set(effects["verdict"]) <= {"helps", "hurts", "no clear effect"}


def test_missing_file(capsys: pytest.CaptureFixture) -> None:
    assert main(["auto", "no_such_file.csv"]) == 1
    res = _last_json(capsys.readouterr().out)
    assert res == {"ok": False, "error": "File not found: no_such_file.csv"}


def test_wrong_column(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["auto", str(SAMPLE), "--text", "tweet", "--out", str(tmp_path)]) == 1
    res = _last_json(capsys.readouterr().out)
    assert not res["ok"] and "no column called 'tweet'" in res["error"]


def test_same_column_twice(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["auto", str(SAMPLE), "--text", "review", "--label", "review", "--out", str(tmp_path)]) == 1
    assert "must be different" in _last_json(capsys.readouterr().out)["error"]
