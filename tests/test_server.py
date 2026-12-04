"""The local web service used by the n8n workflow."""
from __future__ import annotations

import base64
import csv
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from arapreplab.server import make_server, run_request, safe_name

SAMPLE = Path(__file__).resolve().parents[1] / "src" / "arapreplab" / "data" / "sample_reviews.csv"


def _log(folder: Path) -> list:
    with open(folder / "runs_log.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_safe_name_stays_in_the_folder() -> None:
    assert safe_name("../../etc/passwd") == "passwd"
    assert safe_name("C:\\Users\\me\\my data.csv") == "my_data.csv"
    assert safe_name("تغريدات.xlsx") == "تغريدات.xlsx"
    assert safe_name("") == "data"


def test_run_request_returns_results_and_logs(tmp_path: Path) -> None:
    status, body = run_request(tmp_path, SAMPLE.read_bytes(),
                               {"filename": "reviews.csv", "preset": "quick", "topics": "0"})
    assert status == 200 and body["ok"]
    assert set(body["attachments"]) == {"summary_txt", "effects_csv", "effects_png", "report_json"}
    png = base64.b64decode(body["attachments"]["effects_png"]["data"])
    assert png[:4] == b"\x89PNG"
    row = _log(tmp_path)[-1]
    assert row["status"] == "ok" and row["file"] == "reviews.csv" and row["texts"] == "600"


@pytest.mark.parametrize("data, query, message", [
    (b"", {"filename": "x.csv"}, "has no file"),
    (b"a,b\n1,2\n", {"filename": "x.csv", "preset": "fast"}, "Unknown preset"),
    (None, {"filename": "x.csv", "text": "tweet"}, "no column called 'tweet'"),
])
def test_run_request_errors(tmp_path: Path, data: bytes, query: dict, message: str) -> None:
    status, body = run_request(tmp_path, SAMPLE.read_bytes() if data is None else data, query)
    assert status == 400 and not body["ok"] and message in body["error"]
    assert _log(tmp_path)[-1]["status"] == "failed"


def test_http_health_and_unknown_address(tmp_path: Path) -> None:
    srv = make_server("127.0.0.1", 0, tmp_path)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as r:
            assert json.loads(r.read())["ok"] is True
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/nothing", timeout=10)
        assert err.value.code == 404
        req = urllib.request.Request(f"http://127.0.0.1:{port}/auto?filename=x.csv", data=b"", method="POST")
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req, timeout=10)
        assert err.value.code == 400 and "has no file" in json.loads(err.value.read())["error"]
    finally:
        srv.shutdown()
        srv.server_close()
