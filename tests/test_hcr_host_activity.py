"""Focused diagnostic-only checks; no native device or training process."""
import ctypes
import os
import sys
import time

import pytest

from scripts.hcr_host_activity import (
    HostActivitySampler, _BsdInfo, _DarwinTaskReader, _TaskAllInfo, _TaskInfo,
)


class FakeReader:
    available = True
    unavailable_reason = None
    timebase = {"numer": 125, "denom": 3}

    def __init__(self):
        self.start = 100
        self.ppid = 1
        self.available_read = True

    def read(self, pid):
        if not self.available_read:
            return {"available": False, "reason": "proc_pidinfo_unavailable", "errno": 3}
        return {"available": True,
                "identity": {"pid": pid, "ppid": self.ppid, "uid": 501,
                             "start_seconds": self.start, "start_microseconds": 5},
                "counters": {"user_ticks": 100}}


def test_ring_wrap_retains_newest_samples_and_registration_identity():
    reader = FakeReader()
    sampler = HostActivitySampler({"trainer": 1000}, capacity=2, _reader=reader)
    for scheduled in (1.0, 2.0, 3.0):
        sampler._sample(scheduled)
    report = sampler.snapshot()
    assert report["total_samples"] == 3
    assert report["retained_samples"] == 2 and report["evicted_samples"] == 1
    assert [row["scheduled_at"] for row in report["samples"]] == [2.0, 3.0]
    assert report["registered_processes"][0]["identity"]["start_seconds"] == 100


def test_pid_reuse_is_not_attributed_to_original_target():
    reader = FakeReader()
    sampler = HostActivitySampler({"bridge": 1001}, _reader=reader)
    reader.start += 1
    sampler._sample(time.monotonic())
    observed = sampler.snapshot()["samples"][0]["processes"][0]
    assert observed["available"] is False
    assert observed["reason"] == "process_identity_changed"
    assert "counters" not in observed and "identity" not in observed


def test_reparenting_is_not_pid_reuse():
    reader = FakeReader()
    sampler = HostActivitySampler({"bridge": 1001}, _reader=reader)
    reader.ppid = 2
    sampler._sample(time.monotonic())
    assert sampler.snapshot()["samples"][0]["processes"][0]["available"]


def test_initial_expected_start_mismatch_remains_unbound():
    sampler = HostActivitySampler(_reader=FakeReader())
    bound = sampler.add_pid("emulator", 1000, expected_start=(99, 5))
    assert not bound["available"] and bound["identity"] is None
    sampler._sample(time.monotonic())
    assert sampler.snapshot()["samples"][0]["processes"][0]["reason"] == "identity_not_bound"


def test_process_exit_is_explicitly_unavailable():
    reader = FakeReader()
    sampler = HostActivitySampler({"preview": 1000}, _reader=reader)
    reader.available_read = False
    sampler._sample(time.monotonic())
    observed = sampler.snapshot()["samples"][0]["processes"][0]
    assert not observed["available"] and observed["errno"] == 3


def test_dynamic_registration_preserves_old_identity():
    reader = FakeReader()
    sampler = HostActivitySampler({"bridge": 1000}, _reader=reader)
    sampler._sample(time.monotonic())
    sampler.add_pid("bridge", 1001)
    sampler._sample(time.monotonic())
    report = sampler.snapshot()
    assert len(report["registered_processes"]) == 2
    assert [row["processes"][0]["registration"] for row in report["samples"]] == [0, 1]


@pytest.mark.parametrize("interval", [0, -1, True, float("nan"), float("inf"), 0.009])
def test_invalid_intervals_rejected(interval):
    with pytest.raises(ValueError):
        HostActivitySampler(interval_seconds=interval)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS libproc ABI check")
def test_actual_self_counters_identity_and_timebase():
    assert [ctypes.sizeof(k) for k in (_BsdInfo, _TaskInfo, _TaskAllInfo)] == [136, 96, 232]
    reader = _DarwinTaskReader()
    assert reader.available
    first = reader.read(os.getpid())
    assert first["available"] and first["identity"]["pid"] == os.getpid()
    start_cpu = time.process_time()
    while time.process_time() - start_cpu < 0.015:
        pass
    cpu_elapsed = time.process_time() - start_cpu
    last = reader.read(os.getpid())
    measured = sum(last["counters"][k] - first["counters"][k]
                   for k in ("user_cpu_ns", "system_cpu_ns")) / 1e9
    # Wide enough for ordinary overhead, narrow enough to reject treating
    # Apple Silicon's 24MHz Mach ticks as nanoseconds.
    assert 0.5 * cpu_elapsed < measured < 3 * cpu_elapsed
    assert first["identity"] == last["identity"]


def test_thread_stops_with_bounded_ring_and_clock_anchors():
    sampler = HostActivitySampler({"trainer": 1000}, capacity=2, _reader=FakeReader())
    sampler.start()
    sampler._stop.wait(0.065)
    report = sampler.stop()
    assert not report["sampler_thread_alive"]
    assert report["total_samples"] >= 2 and report["retained_samples"] == 2
    assert report["sampler_error_type"] is None
    assert report["start_clock_anchor"]["monotonic_before_ns"] <= report["end_clock_anchor"]["monotonic_after_ns"]
