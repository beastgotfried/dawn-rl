"""Bounded asynchronous delivery for optional live diagnostics."""
from __future__ import annotations

from collections.abc import Callable
import threading


class LatestOnlyWorker:
    """Run one job at a time and replace its single pending job with the newest."""

    def __init__(self, name: str = "subway-diagnostics", *, on_stop: Callable[[], None] | None = None) -> None:
        self.name = name
        self._on_stop = on_stop
        self.error_count = 0
        self.last_error: Exception | None = None
        self._condition = threading.Condition()
        self._pending: Callable[[], None] | None = None
        self._thread: threading.Thread | None = None
        self._closed = False

    def start(self) -> None:
        """Start the daemon explicitly; construction alone creates no thread."""
        with self._condition:
            if self._closed:
                raise RuntimeError(f"{self.name} is closed")
            if self._thread is not None:
                return
            self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
            self._thread.start()

    def submit(self, job: Callable[[], None]) -> bool:
        """Replace the pending job without waiting; return false when unavailable."""
        with self._condition:
            if self._closed or self._thread is None:
                return False
            self._pending = job
            self._condition.notify()
            return True

    def close(self, *, timeout: float = 1.0) -> bool:
        """Stop after the current and latest pending jobs; wait for at most timeout."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            thread = self._thread
        if thread is None:
            return True
        if thread is threading.current_thread():
            return False
        thread.join(max(0.0, float(timeout)))
        return not thread.is_alive()

    def _run(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._closed:
                    self._condition.wait()
                if self._pending is None:
                    break
                job = self._pending
                self._pending = None
            try:
                job()
            except Exception as error:
                self.error_count += 1
                self.last_error = error
                print(
                    f"WARNING: {self.name} dropped a diagnostic job after "
                    f"{type(error).__name__}: {error}",
                    flush=True,
                )
        if self._on_stop is not None:
            self._on_stop()
