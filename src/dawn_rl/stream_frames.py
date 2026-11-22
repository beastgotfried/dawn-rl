"""Project-side receiver for a future supported continuous RGB stream.

This is NOT a live device connector: it opens no endpoint, captures no screen,
and creates no source timestamps. The device integration must deliver complete
RGB888 messages with genuine source timestamps, explicit screen state, and
episode IDs. ``LatestRgbFrameSource`` implements ``realtime.FrameSource`` once
such a producer is connected. No measured live frame rate is implied.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time

import numpy as np

from .realtime import FramePacket


def _number(value: float, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


def _integer(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True)
class ClockSample:
    """One local wall-clock read bracketed by two local monotonic reads."""

    unix_seconds: float
    monotonic_before: float
    monotonic_after: float

    def __post_init__(self):
        for name, value in vars(self).items():
            _number(value, name)
        if self.monotonic_after < self.monotonic_before:
            raise ValueError("monotonic clock sample is reversed")

    @classmethod
    def now(cls) -> ClockSample:
        before = time.monotonic()
        wall = time.time()
        after = time.monotonic()
        return cls(wall, before, after)

    @property
    def offset_bounds(self) -> tuple[float, float]:
        return self.monotonic_before - self.unix_seconds, self.monotonic_after - self.unix_seconds


class ClockMappingError(ValueError):
    """Existing clock rejection plus numeric evidence, without wall timestamps."""

    def __init__(self, message: str, *, anchor: ClockSample, receipt: ClockSample):
        super().__init__(message)
        anchor_low, anchor_high = anchor.offset_bounds
        receipt_low, receipt_high = receipt.offset_bounds
        self.clock_diagnostics = {
            "anchor_span_seconds": anchor.monotonic_after - anchor.monotonic_before,
            "receipt_span_seconds": receipt.monotonic_after - receipt.monotonic_before,
            "offset_low_change_seconds": receipt_low - anchor_low,
            "offset_high_change_seconds": receipt_high - anchor_high,
            "anchor_age_seconds": receipt.monotonic_after - anchor.monotonic_after,
        }


class SameHostClockMapper:
    """Map source Unix microseconds to conservative local monotonic seconds.

    Only for a source using this host's wall clock, such as a local emulator.
    It does not synchronize another machine. Source timestamp estimation error
    must be bounded separately by ``source_uncertainty_seconds``. The caller
    supplies that bound; this adapter does not measure emulator accuracy.

    A fixed offset preserves source ordering. Every receipt checks a fresh
    clock sample for drift/steps. The lower mapping bound is used, including
    the allowed offset movement and source uncertainty, so age checks err on
    the side of considering frames older. A clock step requires a new mapper
    and a new stream/history, never silently retimestamping pending frames.
    """

    def __init__(self, anchor: ClockSample, *, source_uncertainty_seconds: float,
                 max_offset_change_seconds: float = 0.002,
                 max_sample_span_seconds: float = 0.005):
        if not isinstance(anchor, ClockSample):
            raise TypeError("anchor must be a ClockSample")
        self.source_uncertainty_seconds = _number(source_uncertainty_seconds, "source uncertainty")
        self.max_offset_change_seconds = _number(max_offset_change_seconds, "maximum offset change")
        self.max_sample_span_seconds = _number(max_sample_span_seconds, "maximum sample span", positive=True)
        self.anchor = anchor
        self._check_span(anchor)

    def _check_span(self, sample: ClockSample):
        if sample.monotonic_after - sample.monotonic_before > self.max_sample_span_seconds:
            raise ClockMappingError("clock sample has excessive uncertainty",
                                    anchor=self.anchor, receipt=sample)

    def offset_drift_seconds(self, receipt: ClockSample) -> float:
        """Report absolute anchor-bound movement without changing the mapping.

        This is a diagnostic early-warning signal, including clock-sample
        uncertainty. It neither accepts a rejected sample nor renews an epoch.
        ``map_timestamp`` still applies the original directional drift guard.
        """
        if not isinstance(receipt, ClockSample):
            raise TypeError("receipt must be a ClockSample")
        anchor_low, anchor_high = self.anchor.offset_bounds
        current_low, current_high = receipt.offset_bounds
        return max(abs(current_low - anchor_low), abs(current_high - anchor_high))

    def map_timestamp(self, source_timestamp_us: int, *, receipt: ClockSample) -> float:
        _integer(source_timestamp_us, "source timestamp", minimum=1)
        if not isinstance(receipt, ClockSample):
            raise TypeError("receipt must be a ClockSample")
        self._check_span(receipt)
        if receipt.monotonic_before < self.anchor.monotonic_after:
            raise ClockMappingError("receipt predates clock anchor", anchor=self.anchor, receipt=receipt)
        anchor_low, anchor_high = self.anchor.offset_bounds
        current_low, current_high = receipt.offset_bounds
        tolerance = self.max_offset_change_seconds
        if current_low < anchor_low - tolerance or current_high > anchor_high + tolerance:
            raise ClockMappingError("host wall clock changed; restart stream and history",
                                    anchor=self.anchor, receipt=receipt)
        captured_at = (source_timestamp_us / 1_000_000 + anchor_low
                       - tolerance - self.source_uncertainty_seconds)
        if not math.isfinite(captured_at) or not 0 <= captured_at <= receipt.monotonic_after:
            raise ClockMappingError("source timestamp is outside the compatible monotonic clock range",
                                    anchor=self.anchor, receipt=receipt)
        return captured_at


class LatestRgbFrameSource:
    """One-slot complete-frame receiver; stale pending frames are overwritten.

    The producer calls ``publish_rgb`` with immutable, tightly packed RGB888
    bytes. Row order must be declared explicitly. The installed emulator proto
    specifies bottom-up rows; an actual integration must verify this visually.
    Dimensions are fixed for a stream and must match the downstream HUD layout.

    Sequences and source timestamps strictly increase across this stream;
    noncontiguous sequence numbers are valid. Reconnects require a new instance
    and a history reset. Episode IDs may increase, never decrease. After any
    non-gameplay packet, resumed gameplay MUST have a larger episode ID, even
    if the consumer never read that packet. This guarantees a history reset
    when a brief menu/terminal screen is overwritten in the latest-only slot.
    ``gameplay`` is supplied by verified screen-state logic, not inferred from
    dimensions.

    Invalid packets fail the stream closed, discard pending data, and wake
    readers. Each accepted packet can be read at most once. This bounded slot
    cannot prevent an upstream transport from buffering old data: downstream
    freshness guards remain mandatory.
    """

    def __init__(self, *, width: int, height: int, row_order: str,
                 clock_mapper: SameHostClockMapper):
        self.width = _integer(width, "width", minimum=1)
        self.height = _integer(height, "height", minimum=1)
        if self.width * self.height > 16_777_216:
            raise ValueError("stream dimensions exceed the 16 megapixel limit")
        if row_order not in ("top_down", "bottom_up"):
            raise ValueError("row_order must explicitly be top_down or bottom_up")
        if not isinstance(clock_mapper, SameHostClockMapper):
            raise TypeError("clock_mapper must be a SameHostClockMapper")
        self.row_order, self.clock_mapper = row_order, clock_mapper
        self._condition = threading.Condition()
        self._pending: FramePacket | None = None
        self._last: tuple[int, int, int, float] | None = None
        self._resume_after_episode: int | None = None
        self._closed = False
        self._error: Exception | None = None

    def _require_open(self):
        if self._error is not None:
            raise RuntimeError("RGB frame stream failed") from self._error
        if self._closed:
            raise RuntimeError("RGB frame stream is closed")

    def publish_rgb(self, data: bytes, *, source_timestamp_us: int,
                    sequence_id: int, episode_id: int, gameplay: bool,
                    receipt: ClockSample) -> None:
        with self._condition:
            self._require_open()
            try:
                if not isinstance(data, bytes):
                    raise TypeError("RGB payload must be immutable bytes")
                if len(data) != self.width * self.height * 3:
                    raise ValueError("RGB payload length does not match fixed stream dimensions")
                _integer(sequence_id, "sequence ID")
                _integer(episode_id, "episode ID")
                if not isinstance(gameplay, bool):
                    raise ValueError("gameplay must be an explicitly verified boolean")
                if gameplay and self._resume_after_episode is not None and episode_id <= self._resume_after_episode:
                    raise ValueError("resumed gameplay requires a new episode ID to reset history")
                captured_at = self.clock_mapper.map_timestamp(source_timestamp_us, receipt=receipt)
                if self._last is not None:
                    seq, timestamp, episode, received_at = self._last
                    if sequence_id <= seq or source_timestamp_us <= timestamp:
                        raise ValueError("stream sequence IDs and source timestamps must increase")
                    if episode_id < episode or receipt.monotonic_before < received_at:
                        raise ValueError("episode IDs and receipt times must not go backwards")
                pixels = np.frombuffer(data, dtype=np.uint8).reshape(self.height, self.width, 3)
                if self.row_order == "bottom_up":
                    pixels = pixels[::-1]
                pixels = pixels.copy(order="C")
                pixels.flags.writeable = False
                packet = FramePacket(pixels, captured_at, receipt.monotonic_after,
                                     sequence_id, episode_id, gameplay)
                self._last = sequence_id, source_timestamp_us, episode_id, receipt.monotonic_after
                self._resume_after_episode = None if gameplay else episode_id
                self._pending = packet
                self._condition.notify_all()
            except Exception as exc:
                self._error = exc
                self._pending = None
                self._condition.notify_all()
                raise

    def read_latest(self, timeout_seconds: float) -> FramePacket | None:
        timeout = _number(timeout_seconds, "read timeout")
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                if self._error is not None:
                    raise RuntimeError("RGB frame stream failed") from self._error
                if self._closed:
                    return None
                if self._pending is not None:
                    packet, self._pending = self._pending, None
                    return packet
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(min(remaining, threading.TIMEOUT_MAX))

    def fail(self, error: Exception) -> None:
        if not isinstance(error, Exception):
            raise TypeError("stream failure must be an Exception")
        with self._condition:
            if not self._closed and self._error is None:
                self._error = error
            self._pending = None
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify_all()
