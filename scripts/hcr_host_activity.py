"""Bounded, read-only macOS process activity for native timing diagnostics.

No subprocesses, filesystem writes, process control, or argument/environment
inspection occur here.  Call ``snapshot`` after collection and cleanup, then
persist that value outside the timing-critical path.  CPU, run-state and wake
delay observations are correlations, not proof of scheduler/host causation.

The ctypes layouts match the public SDK's sys/proc_info.h.  XNU's
osfmk/kern/bsd_kern.c fills task CPU totals in Mach absolute-time units;
mach_timebase_info supplies their nanosecond conversion on the actual host.
"""
from __future__ import annotations

from collections import deque
import ctypes
from datetime import datetime, timezone
import math
import re
import sys
import threading
import time
from typing import Mapping


class _BsdInfo(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint32) for name in (
            "flags", "status", "xstatus", "pid", "ppid", "uid", "gid",
            "ruid", "rgid", "svuid", "svgid", "reserved")
    ] + [
        ("comm", ctypes.c_char * 16), ("name", ctypes.c_char * 32),
        *[(name, ctypes.c_uint32) for name in (
            "nfiles", "pgid", "pjobc", "tdev", "tpgid")],
        ("nice", ctypes.c_int32), ("start_seconds", ctypes.c_uint64),
        ("start_microseconds", ctypes.c_uint64),
    ]


class _TaskInfo(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint64) for name in (
            "virtual_bytes", "resident_bytes", "user_ticks", "system_ticks",
            "live_thread_user_ticks", "live_thread_system_ticks")
    ] + [
        (name, ctypes.c_int32) for name in (
            "policy", "faults", "pageins", "cow_faults", "messages_sent",
            "messages_received", "syscalls_mach", "syscalls_unix",
            "context_switches", "thread_count", "running_or_runnable_threads",
            "priority")
    ]


class _TaskAllInfo(ctypes.Structure):
    _fields_ = [("bsd", _BsdInfo), ("task", _TaskInfo)]


class _Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


class _DarwinTaskReader:
    """One libproc call binds each sample to the same kernel process record."""

    def __init__(self):
        self.available = False
        self.unavailable_reason = "unsupported_platform"
        self.timebase = None
        if sys.platform != "darwin":
            return
        if (ctypes.sizeof(_BsdInfo), ctypes.sizeof(_TaskInfo),
                ctypes.sizeof(_TaskAllInfo)) != (136, 96, 232):
            self.unavailable_reason = "unsupported_struct_layout"
            return
        try:
            self._libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
            self._system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            self._read = self._libproc.proc_pidinfo
            self._read.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                   ctypes.c_void_p, ctypes.c_int]
            self._read.restype = ctypes.c_int
            timebase_info = self._system.mach_timebase_info
            timebase_info.argtypes = [ctypes.POINTER(_Timebase)]
            timebase_info.restype = ctypes.c_int
            ratio = _Timebase()
            if timebase_info(ctypes.byref(ratio)) != 0 or not ratio.numer or not ratio.denom:
                self.unavailable_reason = "timebase_unavailable"
                return
            self.timebase = {"numer": int(ratio.numer), "denom": int(ratio.denom)}
        except (AttributeError, OSError):
            self.unavailable_reason = "libproc_unavailable"
            return
        self.available = True
        self.unavailable_reason = None

    def read(self, pid):
        if not self.available:
            return {"available": False, "reason": self.unavailable_reason}
        value = _TaskAllInfo()
        ctypes.set_errno(0)
        count = self._read(pid, 2, 0, ctypes.byref(value), ctypes.sizeof(value))
        if count != ctypes.sizeof(value):
            return {"available": False, "reason": "proc_pidinfo_unavailable",
                    "errno": ctypes.get_errno(), "returned_bytes": count}
        bsd, task = value.bsd, value.task
        if bsd.pid != pid or bsd.start_microseconds >= 1_000_000:
            return {"available": False, "reason": "invalid_identity_fields"}
        counters = {name: int(getattr(task, name)) for name, _ in _TaskInfo._fields_}
        ratio = self.timebase
        counters.update(
            user_cpu_ns=task.user_ticks * ratio["numer"] // ratio["denom"],
            system_cpu_ns=task.system_ticks * ratio["numer"] // ratio["denom"],
        )
        return {
            "available": True,
            "identity": {"pid": int(bsd.pid), "ppid": int(bsd.ppid),
                         "uid": int(bsd.uid), "start_seconds": int(bsd.start_seconds),
                         "start_microseconds": int(bsd.start_microseconds)},
            "status": int(bsd.status), "flags": int(bsd.flags),
            "counters": counters,
        }


def _clock_anchor():
    before = time.monotonic_ns()
    wall = time.time_ns()
    after = time.monotonic_ns()
    return {"monotonic_before_ns": before, "utc_unix_ns": wall,
            "monotonic_after_ns": after,
            "utc_iso": datetime.fromtimestamp(wall / 1e9, timezone.utc).isoformat()}


def _same_process(observed, expected):
    # PPID can change when a parent exits; it is evidence, not PID identity.
    return isinstance(observed, dict) and all(
        observed.get(field) == expected[field]
        for field in ("pid", "start_seconds", "start_microseconds"))


class HostActivitySampler:
    """Observe explicitly supplied PIDs; no process discovery or intervention.

    ``add_pid`` reads and binds a PID's start identity.  An optional
    ``expected_start=(seconds, microseconds)`` enforces a previously observed
    identity.  Reuse of a PID is recorded as unavailable, never attributed to
    the old process.  Targets may be added between episodes or after workers
    are spawned.  Old registrations remain in the export for provenance.
    """

    def __init__(self, pids: Mapping[str, int] | None = None, *,
                 interval_seconds=0.02, capacity=4096, _reader=None):
        if (isinstance(interval_seconds, bool)
                or not isinstance(interval_seconds, (int, float))
                or not math.isfinite(interval_seconds) or not 0.01 <= interval_seconds <= 1):
            raise ValueError("sampling interval must be finite and within 10ms..1s")
        if type(capacity) is not int or not 1 <= capacity <= 100_000:
            raise ValueError("capacity must be an integer within 1..100000")
        self.interval_seconds = float(interval_seconds)
        self._reader = _DarwinTaskReader() if _reader is None else _reader
        self._rows = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._targets = {}
        self._registrations = []
        self._stop = threading.Event()
        self._thread = None
        self._total = 0
        self._missed_ticks = 0
        self._thread_cpu_ns = 0
        self._start_anchor = None
        self._end_anchor = None
        self._error_type = None
        for label, pid in (pids or {}).items():
            self.add_pid(label, pid)

    def add_pid(self, label, pid, *, expected_start=None):
        if not isinstance(label, str) or re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", label) is None:
            raise ValueError("process label must be a short identifier")
        if type(pid) is not int or not 0 < pid <= 2**31 - 1:
            raise ValueError("PID must be a positive signed 32-bit integer")
        if expected_start is not None and (
                not isinstance(expected_start, (tuple, list)) or len(expected_start) != 2
                or any(type(v) is not int or v < 0 for v in expected_start)
                or expected_start[1] >= 1_000_000):
            raise ValueError("expected start must contain integer seconds and microseconds")
        observation = self._reader.read(pid)
        identity = observation.get("identity") if observation.get("available") else None
        if identity is not None and expected_start is not None and (
                identity["start_seconds"], identity["start_microseconds"]) != tuple(expected_start):
            observation = {"available": False, "reason": "initial_identity_mismatch"}
            identity = None
        with self._lock:
            registration = {"registration": len(self._registrations), "label": label,
                            "pid": pid, "added_at": time.monotonic(),
                            "identity": identity, "available": identity is not None}
            if identity is None:
                registration["initial_unavailable"] = observation
            self._registrations.append(registration)
            self._targets[label] = registration
        return dict(registration)

    def start(self):
        if self._thread is not None:
            raise RuntimeError("sampler instances may be started only once")
        self._start_anchor = _clock_anchor()
        self._thread = threading.Thread(target=self._run, name="hcr-host-activity", daemon=True)
        self._thread.start()
        return self

    def _sample(self, scheduled_at):
        started = time.monotonic()
        cpu_start = time.thread_time_ns()
        with self._lock:
            targets = tuple(self._targets.values())
        records = []
        for target in targets:
            before = time.monotonic()
            expected = target["identity"]
            observation = (self._reader.read(target["pid"]) if expected is not None else
                           {"available": False, "reason": "identity_not_bound"})
            if observation.get("available") and not _same_process(observation.get("identity"), expected):
                observation = {"available": False, "reason": "process_identity_changed"}
            records.append({"registration": target["registration"],
                            "read_started_at": before, "read_completed_at": time.monotonic(),
                            **observation})
        ended = time.monotonic()
        row = {"scheduled_at": scheduled_at, "started_at": started, "completed_at": ended,
               "wake_lateness_seconds": max(0.0, started - scheduled_at), "processes": records}
        cpu_ns = time.thread_time_ns() - cpu_start
        row["sampler_thread_cpu_ns"] = cpu_ns
        with self._lock:
            self._rows.append(row)
            self._total += 1
            self._thread_cpu_ns += cpu_ns
        return ended

    def _run(self):
        due = time.monotonic()
        try:
            while not self._stop.is_set():
                ended = self._sample(due)
                due += self.interval_seconds
                if due <= ended:
                    missed = int((ended - due) / self.interval_seconds) + 1
                    due += missed * self.interval_seconds
                    self._missed_ticks += missed
                self._stop.wait(max(0.0, due - time.monotonic()))
        except Exception as error:
            # Never export an arbitrary exception string, command, or payload.
            self._error_type = next((kind.__name__ for kind in (
                MemoryError, OSError, ValueError, TypeError, RuntimeError)
                if isinstance(error, kind)), "ExternalError")

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._end_anchor = _clock_anchor()
        return self.snapshot()

    def snapshot(self):
        with self._lock:
            rows, registrations, total = list(self._rows), list(self._registrations), self._total
        return {
            "schema_version": 1, "kind": "bounded_host_process_activity",
            "available": bool(self._reader.available),
            "unavailable_reason": self._reader.unavailable_reason,
            "api": "libproc.proc_pidinfo(PROC_PIDTASKALLINFO)",
            "cpu_timebase": self._reader.timebase,
            "interval_seconds": self.interval_seconds, "capacity": self._rows.maxlen,
            "total_samples": total, "retained_samples": len(rows),
            "evicted_samples": max(0, total - len(rows)), "missed_ticks": self._missed_ticks,
            "sampler_thread_cpu_ns": self._thread_cpu_ns,
            "sampler_thread_alive": bool(self._thread is not None and self._thread.is_alive()),
            "sampler_error_type": self._error_type,
            "start_clock_anchor": self._start_anchor, "end_clock_anchor": self._end_anchor,
            "registered_processes": registrations, "samples": rows,
            "scope": "Cumulative process counters include all threads. Sampler CPU is included in its owning process. Read spans are not simultaneous across targets. No GPU or per-frame producer timestamps are measured.",
            "interpretation": "CPU deltas, runnable threads and sampler wake delay cannot by themselves distinguish descheduling, locks, I/O, GPU waits, or frame-production delay. Signed 32-bit task event counters may saturate; do not treat them as unbounded.",
        }

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()
