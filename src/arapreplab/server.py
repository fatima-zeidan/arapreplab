"""A small web service on this computer, so other programs such as n8n or a script can run an analysis.

Start it with ``arapreplab serve``. It listens on http://127.0.0.1:8765 and only accepts connections from this
computer unless you pass another ``--host``. Nothing is sent anywhere: files are kept in the run folder.

    GET  /health                     {"ok": true, "version": ...}
    POST /auto?filename=data.csv     the body is the file itself (CSV, TSV or Excel)

Optional query parameters for /auto: ``text``, ``label`` (column names, guessed if left out), ``preset``
(quick, standard or thorough), ``topics`` and ``seed``. The answer is the same JSON as ``arapreplab auto``, plus
``run_id`` and ``attachments``: the summary, the effects table, the effects chart and the full report, each as
``{"fileName", "mimeType", "data"}`` with the data in base64, ready to attach to an email.

Every run, successful or not, gets a line in ``runs_log.csv`` in the run folder, which opens in Excel.
Runs are done one at a time; a second request waits for the first to finish.
"""
from __future__ import annotations

import base64
import csv
import json
import re
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
from urllib.parse import parse_qs, urlparse

from . import __version__
from .cli import PRESETS, analyse_file

MAX_UPLOAD = 50 * 1024 * 1024  # 50 MB, far more than a spreadsheet of texts needs
ATTACH = {"summary.txt": "text/plain", "effects.csv": "text/csv", "effects.png": "image/png",
          "report.json": "application/json"}
LOG_FIELDS = ["finished_at", "status", "file", "texts", "classes", "preset", "recommended", "macro_f1", "accuracy",
              "majority_macro_f1", "minutes", "results_folder", "error"]
_ONE_AT_A_TIME = threading.Lock()


def safe_name(name: str) -> str:
    """A file name that cannot leave the run folder: no folders, no odd characters."""
    name = Path(name.replace("\\", "/")).name
    stem, dot, ext = name.rpartition(".")
    stem = re.sub(r"[^\w\-]+", "_", stem if dot else name, flags=re.UNICODE).strip("_") or "data"
    ext = re.sub(r"[^A-Za-z0-9]", "", ext)[:5] if dot else ""
    return f"{stem[:60]}.{ext}" if ext else stem[:60]


def append_log(folder: Path, row: Dict[str, object]) -> None:
    """Add one line to runs_log.csv, writing the header the first time."""
    path = folder / "runs_log.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def run_request(folder: Path, data: bytes, query: Dict[str, str]) -> Tuple[int, Dict[str, object]]:
    """Save the upload, analyse it and return (HTTP status, JSON answer). Used by the handler and the tests."""
    filename = safe_name(query.get("filename", "data.csv"))
    preset = query.get("preset", "standard").lower()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + Path(filename).stem[:30]
    run_dir = folder / run_id
    log = {"finished_at": "", "file": filename, "preset": preset, "results_folder": str(run_dir)}
    try:
        if not data:
            raise ValueError("The request has no file. Send the file itself as the request body.")
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Use one of: {', '.join(PRESETS)}.")
        topics = int(query.get("topics", 5))
        seed = int(query.get("seed", 42))
        run_dir.mkdir(parents=True, exist_ok=True)
        src = run_dir / filename
        src.write_bytes(data)
        with _ONE_AT_A_TIME:
            result = analyse_file(src, query.get("text") or None, query.get("label") or None, preset, seed, topics,
                                  run_dir / "results",
                                  dedup=query.get("dedup", "").lower() in ("1", "true", "yes", "on"))
    except Exception as exc:  # the caller gets the reason, and the log keeps it too
        message = str(exc).split("\n")[0] or type(exc).__name__
        append_log(folder, {**log, "finished_at": datetime.now().isoformat(timespec="seconds"), "status": "failed",
                            "results_folder": str(run_dir) if run_dir.exists() else "", "error": message})
        return 400, {"ok": False, "error": message, "run_id": run_id}
    files = {name: Path(str(p)) for name, p in dict(result["files"]).items()}
    result["run_id"] = run_id
    result["attachments"] = {name.replace(".", "_"): {"fileName": name, "mimeType": mime,
                                                     "data": base64.b64encode(files[name].read_bytes()).decode()}
                             for name, mime in ATTACH.items()}
    append_log(folder, {**log, "finished_at": datetime.now().isoformat(timespec="seconds"), "status": "ok",
                        "texts": result["texts"], "classes": "; ".join(f"{k} {v}" for k, v in dict(result["classes"]).items()),
                        "recommended": result["recommended"], "macro_f1": result["macro_f1"],
                        "accuracy": result["accuracy"], "majority_macro_f1": result["majority_macro_f1"],
                        "minutes": result["minutes"]})
    return 200, result


class Server(ThreadingHTTPServer):
    """The HTTP server, with the folder where runs are kept."""

    def __init__(self, address: Tuple[str, int], folder: Path) -> None:
        super().__init__(address, Handler)
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)


class Handler(BaseHTTPRequestHandler):
    """Answers /health and /auto."""

    server: Server

    server_version = f"AraPrepLab/{__version__}"

    def _send(self, status: int, body: Dict[str, object]) -> None:
        """Send a JSON answer."""
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802 (name set by http.server)
        """Health check, so n8n or a person can see that the service is running."""
        if urlparse(self.path).path in ("/", "/health"):
            self._send(200, {"ok": True, "name": "AraPrepLab", "version": __version__})
        else:
            self._send(404, {"ok": False, "error": "Unknown address. Use GET /health or POST /auto."})

    def do_POST(self) -> None:  # noqa: N802
        """Run an analysis on the uploaded file."""
        url = urlparse(self.path)
        if url.path != "/auto":
            self._send(404, {"ok": False, "error": "Unknown address. Use POST /auto."})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD:
            self._send(413, {"ok": False, "error": "The file is larger than 50 MB."})
            return
        data = self.rfile.read(length) if length else b""
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        t0 = time.perf_counter()
        print(f"{datetime.now():%H:%M:%S}  analysing {query.get('filename', 'data.csv')} ...", flush=True)
        status, body = run_request(self.server.folder, data, query)
        outcome = body.get("recommended") if body.get("ok") else f"failed: {body.get('error')}"
        print(f"{datetime.now():%H:%M:%S}  done in {(time.perf_counter() - t0) / 60:.1f} min, {outcome}", flush=True)
        self._send(status, body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the console to the two lines per run printed above."""


def make_server(host: str = "127.0.0.1", port: int = 8765,
                folder: Union[str, Path, None] = None) -> Server:
    """Create the server without starting it (the tests start it in a thread)."""
    return Server((host, port), Path(folder or Path.home() / "arapreplab_runs"))


def serve(host: str = "127.0.0.1", port: int = 8765, folder: Optional[Union[str, Path]] = None) -> None:
    """Run until Ctrl+C."""
    from .io.console import utf8_output

    utf8_output()
    srv = make_server(host, port, folder)
    print(f"AraPrepLab {__version__} is listening on http://{host}:{port}")
    print(f"Files, results and runs_log.csv go to {srv.folder}")
    print("Leave this window open while n8n uses it. Press Ctrl+C to stop.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        srv.server_close()
