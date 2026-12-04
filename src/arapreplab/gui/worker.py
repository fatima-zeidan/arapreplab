"""Run long computations in a worker thread; the GUI polls with ``after()``."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
import traceback
from typing import Any, Callable, Optional


class BackgroundTask:
    """Run ``fn(progress, should_stop)`` in a daemon thread.

    The GUI thread calls :meth:`poll` via ``widget.after`` so Tk is only ever
    touched from the main thread.
    """

    def __init__(self, widget: tk.Misc, fn: Callable[..., Any], on_done: Callable[[Any], None],
                 on_error: Callable[[str], None], on_progress: Optional[Callable[[int, int, str], None]] = None,
                 interval_ms: int = 100) -> None:
        self.widget = widget
        self.fn = fn
        self.on_done = on_done
        self.on_error = on_error
        self.on_progress = on_progress
        self.interval_ms = interval_ms
        self._q: "queue.Queue[tuple]" = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "BackgroundTask":
        """Start the thread and begin polling."""
        self._thread.start()
        self.widget.after(self.interval_ms, self.poll)
        return self

    def cancel(self) -> None:
        """Ask the running experiment to stop."""
        self._stop.set()

    @property
    def running(self) -> bool:
        """True while the thread is still working."""
        return self._thread.is_alive()

    def _run(self) -> None:
        """Thread body: run the function and queue the result or the error."""
        try:
            result = self.fn(lambda d, t, m: self._q.put(("progress", (d, t, m))), self._stop.is_set)
            self._q.put(("done", result))
        except Exception as exc:  # noqa: BLE001 - report every failure to the user
            self._q.put(("error", f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc(limit=3)}"))

    def poll(self) -> None:
        """Called with after(): handle queued messages, then poll again unless finished."""
        last_progress = None
        try:
            while True:
                kind, payload = self._q.get_nowait()
                if kind == "progress":
                    last_progress = payload
                elif kind == "done":
                    self.on_done(payload)
                    return
                else:
                    self.on_error(payload)
                    return
        except queue.Empty:
            pass
        if last_progress and self.on_progress:
            self.on_progress(*last_progress)
        self.widget.after(self.interval_ms, self.poll)
