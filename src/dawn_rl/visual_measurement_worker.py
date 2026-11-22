"""One immutable-frame measurement job; no reward state, device or policy IO."""
from concurrent.futures import Future
import threading

from .thread_runtime import request_interactive_thread_qos


class VisualMeasurementWorker:
    def __init__(self, shaper):
        self._shaper = shaper
        self._condition = threading.Condition()
        self._job = None
        self._future = None
        self._stop = False
        self._ready = threading.Event()
        self._error = None
        self.qos = {}
        self._thread = threading.Thread(target=self._run, name='dawn-visual-measurement', daemon=True)
        self._thread.start()
        if not self._ready.wait(1.0):
            self.close()
            raise RuntimeError('visual measurement worker did not initialize')
        if self._error is not None:
            raise self._error

    def submit(self, pixels, identity):
        with self._condition:
            if self._stop or (self._future is not None and not self._future.done()):
                raise RuntimeError('visual measurement job already active or closed')
            if not hasattr(pixels, 'flags') or pixels.flags.writeable or not pixels.flags.owndata:
                raise ValueError('visual measurement requires immutable source pixels')
            self._future = Future()
            # Ownership starts on submission, including the queued interval;
            # cancellation cannot make an in-flight job appear reusable.
            self._future.set_running_or_notify_cancel()
            self._job = (pixels, tuple(identity), self._future)
            self._condition.notify()
            return self._future

    def _run(self):
        try:
            self.qos = request_interactive_thread_qos()
        except BaseException as error:
            self._error = error
            self._stop = True
        finally:
            self._ready.set()
        while True:
            with self._condition:
                while self._job is None and not self._stop:
                    self._condition.wait()
                if self._stop:
                    return
                pixels, identity, future = self._job
                self._job = None
            try:
                future.set_result(self._shaper.measure(pixels, identity))
            except BaseException as error:
                future.set_exception(error)
            finally:
                pixels = identity = future = None

    def close(self):
        with self._condition:
            self._stop = True
            if self._job is not None:
                self._job[2].set_exception(RuntimeError('visual measurement worker closed'))
                self._job = None
            self._condition.notify()
        self._thread.join(timeout=1.0)
        if self._thread.is_alive():
            raise RuntimeError('visual measurement worker did not stop')
