"""Continuous-frame race environment for the live PPO collector.

The source owns a persistent stream; this module never requests a screenshot.
The control backend owns held contacts; driving never uses taps/long presses.
Menu taps are confined to the observed reset/pause state machine.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any

import numpy as np

from .hcr import HCRAction
from .hud_observations import HudCalibration, HudObservationBuilder
from .realtime import TimingConfig
from .thread_runtime import request_interactive_thread_qos


class LiveEnvironmentError(RuntimeError):
    """A live transition cannot be trusted; the pending rollout must be discarded."""


class LiveTimingError(LiveEnvironmentError):
    """A missed live deadline; retry only after a confirmed halt and reset."""


class GameplayGap(LiveEnvironmentError):
    """One source gap interrupted an acknowledged action between gameplay frames."""

    def __init__(self, sample, receipt, *, release_receipt=None, interrupted_until=None):
        super().__init__('invalid screen or source gap during an action')
        self.sample = sample
        self.receipt = receipt
        # A second release could mask a rejected first receipt.
        self.release_receipt = release_receipt
        self.interrupted_until = interrupted_until


class TerminalBeforeDispatch(RuntimeError):
    """A verified terminal extends the preceding action; no new input ran."""

    def __init__(self, reward: float, info: dict):
        super().__init__("terminal observed before dispatch of the next sampled action")
        self.reward, self.info = reward, info


def _wait_until(deadline: float) -> None:
    """Wait without giving the OS one long, freely coalesced final timer.

    Sleep coarsely first while >10 ms remain, step in bounded 1 ms sleeps
    until 1 ms remains, then use short sub-millisecond sleeps so wakeups stay
    tight without busy-spinning or stalling fake clocks in tests.
    """
    remaining = deadline - time.monotonic()
    if remaining > 0.010:
        time.sleep(remaining - 0.010)
    while (remaining := deadline - time.monotonic()) > 0.001:
        time.sleep(min(0.001, remaining))
    while (remaining := deadline - time.monotonic()) > 0:
        time.sleep(min(0.00025, remaining))


@dataclass(frozen=True)
class RaceControls:
    """Verified original-display coordinates, independent of stream resolution."""

    start: tuple[int, int] = (1798, 730)
    start_regular: tuple[int, int] | None = (1260, 930)
    pause: tuple[int, int] = (2234, 80)
    restart: tuple[int, int] = (1260, 470)
    terminal_restart: tuple[int, int] | None = None
    bonus_dismiss: tuple[int, int] | None = None
    revive_dismiss: tuple[int, int] | None = None

    def __post_init__(self):
        for name, point in vars(self).items():
            if point is None and name in {"start_regular", "terminal_restart", "bonus_dismiss", "revive_dismiss"}:
                continue
            if (not isinstance(point, (list, tuple)) or len(point) != 2
                    or any(type(value) is not int or value < 0 for value in point)):
                raise ValueError(f"{name} must contain two nonnegative integer coordinates")
            object.__setattr__(self, name, tuple(point))


@dataclass(frozen=True)
class LiveEnvConfig:
    reset_timeout_seconds: float = 15.0
    pause_timeout_seconds: float = 3.0
    frame_timeout_seconds: float = 0.25
    max_episode_seconds: float = 60.0
    max_initial_distance_m: float = 2.0
    # Gameplay outcomes must leave room for visual reward and policy work.
    # The input freshness bound remains an independent upper limit.
    max_visual_selection_age_seconds: float = 0.020
    diagnostic_trace: bool = False

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == "diagnostic_trace":
                if type(value) is not bool:
                    raise ValueError("diagnostic_trace must be a boolean")
                continue
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class RaceSnapshot:
    images: dict[str, np.ndarray] | None
    reading: Any
    captured_at: float
    received_at: float
    sequence_id: int
    generation: int
    valid_frames: int
    published_at: float
    invalidations: int = 0
    frame_timestamps: tuple[float, ...] = ()
    frame_sequence_ids: tuple[int, ...] = ()
    # The native transport supplies an owned read-only RGB buffer. Keeping a
    # reference preserves the actual source frame, not a reconstructed model
    # observation, without copying or encoding it in the live control path.
    diagnostic_pixels: np.ndarray | None = field(default=None, repr=False, compare=False)
    decoded_at: float | None = None
    shared_published_at: float | None = None
    shared_taken_at: float | None = None
    recognition_started_at: float | None = None
    recognition_completed_at: float | None = None
    history_completed_at: float | None = None
    clock_offset_drift_seconds: float | None = None
    recognition_cpu_seconds: float | None = None
    history_cpu_seconds: float | None = None
    preprocessing_started_at: float | None = None
    preprocessing_completed_at: float | None = None
    preprocessing_cpu_seconds: float | None = None
    preprocessing_submitted_at: float | None = None
    preprocessing_wait_started_at: float | None = None
    preprocessing_returned_at: float | None = None
    grpc_deserialize_started_at: float | None = None
    grpc_deserialize_completed_at: float | None = None
    grpc_deserialize_cpu_seconds: float | None = None
    grpc_next_started_at: float | None = None
    grpc_iterator_returned_at: float | None = None


_MAX_DIAGNOSTIC_FRAME_BYTES = 4 * 1024 * 1024
_VISION_DETAILS = frozenset({
    "travelled-distance glyph segmentation failed", "no labelled distance glyphs",
    "unrecognised or ambiguous travelled-distance glyph",
    "travelled-distance suffix/order check failed", "labelled glyph-template match",
    "no unique calibrated screen state", "calibrated screen-patch match",
})


def _diagnostic_pixels(pixels):
    if (not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8
            or pixels.ndim != 3 or pixels.shape[2] != 3
            or not 0 < pixels.nbytes <= _MAX_DIAGNOSTIC_FRAME_BYTES):
        return None
    if pixels.flags.owndata and not pixels.flags.writeable:
        return pixels
    # Adapters with reused/writable storage must not mutate retained evidence.
    owned = pixels.copy()
    owned.flags.writeable = False
    return owned


def _diagnostic_number(value):
    if type(value) not in (int, float):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        return None


def _diagnostic_integer(value):
    return value if type(value) is int and 0 <= value < 2 ** 63 else None


_CAPTURE_SOURCE_FIELDS = (
    "captured_at", "received_at", "decoded_at", "shared_published_at", "shared_taken_at",
    "grpc_deserialize_started_at", "grpc_deserialize_completed_at", "grpc_deserialize_cpu_seconds",
    "grpc_next_started_at", "grpc_iterator_returned_at",
)


def _safe_capture_progress(value):
    if not isinstance(value, dict):
        return None
    stages = {"starting", "source_read", "source_idle", "source_frame", "preparation_submit",
              "recognition", "state_update", "preparation_wait", "history", "publication", "closed"}
    stage = value.get("stage")
    result = {
        "stage": stage if isinstance(stage, str) and stage in stages else "unknown",
        "entered_at": _diagnostic_number(value.get("entered_at")),
        "observed_at": _diagnostic_number(value.get("observed_at")),
        "worker_error": value.get("worker_error") is True,
        "stop_requested": value.get("stop_requested") is True,
        "frame": None,
        "source_progress": None,
    }
    frame = value.get("frame")
    if isinstance(frame, dict):
        result["frame"] = {"sequence_id": _diagnostic_integer(frame.get("sequence_id")),
                           **{name: _diagnostic_number(frame.get(name)) for name in _CAPTURE_SOURCE_FIELDS}}
    source = value.get("source_progress")
    if isinstance(source, dict):
        source_stage = source.get("stage")
        result["source_progress"] = {
            "stage": source_stage if isinstance(source_stage, str) and source_stage in {"receive", "decode", "publish", "stopped"} else "unknown",
            "source_sequence_id": _diagnostic_integer(source.get("source_sequence_id")),
            "frame_scope": "most_recently_decoded_frame; receive/decode may be awaiting a newer frame",
            **{name: _diagnostic_number(source.get(name)) for name in (
                "entered_at", "captured_at", "received_at", "decoded_at", "shared_published_at", "observed_at",
                "grpc_deserialize_started_at", "grpc_deserialize_completed_at", "grpc_iterator_returned_at")},
        }
    return result


def _pending_capture_metadata(capture):
    try:
        pending = getattr(capture, "pending_metadata", None)
        return pending() if callable(pending) else None
    except Exception:
        return None  # Diagnostic acquisition cannot replace the original failure.


def _safe_frame_metadata(value):
    if not isinstance(value, dict):
        return None
    state = value.get("state")
    reason = value.get("terminal_reason")
    result = {
        "state": state if state in ("gameplay", "terminal", "menu", "promotion", "paused", "bonus", "unknown") else "unknown",
        "terminal_reason": reason if reason in (None, "terminal", "crash", "out_of_fuel", "revive_prompt", "revive_prompt_obscured", "driver_down") else "other",
    }
    if isinstance(value.get("detail"), str) and value["detail"] in _VISION_DETAILS:
        result["detail"] = value["detail"]
    for name in ("captured_at", "received_at", "published_at", "distance_m", "distance_confidence", "state_confidence",
                 "decoded_at", "shared_published_at", "shared_taken_at", "recognition_started_at",
                 "recognition_completed_at", "history_completed_at", "clock_offset_drift_seconds",
                 "recognition_cpu_seconds", "history_cpu_seconds", "preprocessing_started_at",
                 "preprocessing_completed_at", "preprocessing_cpu_seconds",
                 "preprocessing_submitted_at", "preprocessing_wait_started_at", "preprocessing_returned_at",
                 "grpc_deserialize_started_at", "grpc_deserialize_completed_at", "grpc_deserialize_cpu_seconds",
                 "grpc_next_started_at", "grpc_iterator_returned_at"):
        result[name] = _diagnostic_number(value.get(name))
    for name in ("sequence_id", "generation", "invalidations", "valid_frames"):
        result[name] = _diagnostic_integer(value.get(name))
    for name, clean in (("frame_timestamps", _diagnostic_number), ("frame_sequence_ids", _diagnostic_integer)):
        values = value.get(name)
        result[name] = [clean(item) for item in values[-4:]] if isinstance(values, (list, tuple)) else []
    return result


def _snapshot_metadata(sample: RaceSnapshot | None) -> dict | None:
    if sample is None:
        return None
    reading = sample.reading
    return _safe_frame_metadata({
        "state": reading.state, "terminal_reason": reading.terminal_reason,
        "distance_m": reading.distance_m, "distance_confidence": reading.confidence,
        "state_confidence": getattr(reading, "state_confidence", None),
        "detail": getattr(reading, "detail", None),
        **{name: getattr(sample, name) for name in (
            "captured_at", "received_at", "published_at", "sequence_id", "generation",
            "invalidations", "valid_frames", "frame_timestamps", "frame_sequence_ids",
            "decoded_at", "shared_published_at", "shared_taken_at", "recognition_started_at",
            "recognition_completed_at", "history_completed_at", "clock_offset_drift_seconds",
            "recognition_cpu_seconds", "history_cpu_seconds", "preprocessing_started_at",
            "preprocessing_completed_at", "preprocessing_cpu_seconds",
            "preprocessing_submitted_at", "preprocessing_wait_started_at", "preprocessing_returned_at",
            "grpc_deserialize_started_at", "grpc_deserialize_completed_at", "grpc_deserialize_cpu_seconds",
            "grpc_next_started_at", "grpc_iterator_returned_at")},
    })


def sanitize_environment_diagnostics(value: dict) -> dict:
    """Bound and allowlist diagnostic metadata before any external reporting."""
    if not isinstance(value, dict):
        raise ValueError("environment diagnostics must be a metadata dictionary")
    result = {"schema_version": 1, "scope": "live_race_environment",
              "failure_latched": value.get("failure_latched") is True,
              "previous": _safe_frame_metadata(value.get("previous")),
              "current": _safe_frame_metadata(value.get("current"))}
    if value.get("diagnostics_unavailable") is True:
        result["diagnostics_unavailable"] = True
    if "capture_progress" in value:
        result["capture_progress"] = _safe_capture_progress(value["capture_progress"])
    kind = value.get("failure_kind")
    if kind is not None:
        result["failure_kind"] = kind if kind in ("timing", "environment", "external", "stream_renewal", "halt") else "external"
    if "renewal_stage" in value:
        stage = value["renewal_stage"]
        result["renewal_stage"] = stage if stage in (
            "boundary_check", "stopped_frame", "capture_close", "transport_close",
            "cleanup_verification", "transport_create", "capture_create", "reset_budget",
        ) else "unknown"
    if "halt_stage" in value:
        stage = value["halt_stage"]
        result["halt_stage"] = stage if stage in (
            "release", "initial_frame", "freshness", "revive_calibration",
            "revive_dismiss", "pause", "next_frame", "timeout",
        ) else "unknown"
    if "halt_menu_action" in value:
        action = value["halt_menu_action"]
        result["halt_menu_action"] = action if action in (None, "pause", "revive_dismiss") else "unknown"
    for name in ("halt_entry", "halt_menu_frame"):
        if name in value:
            result[name] = _safe_frame_metadata(value[name])
    for name in ("failed_at", "held_until", "next_control_tick", "halt_started_at"):
        if name in value:
            result[name] = _diagnostic_number(value[name])
    if "last_visual_measurement_ms" in value:
        result["last_visual_measurement_ms"] = _diagnostic_number(value["last_visual_measurement_ms"])
    if "collection_phase" in value:
        phase = value["collection_phase"]
        result["collection_phase"] = phase if phase in ("observation", "inference", "bootstrap", "action", "outcome", "reset") else "other"
    for name in ("episode_id", "stream_epoch", "sampled_action", "held_action"):
        if name in value:
            result[name] = _diagnostic_integer(value[name])
    trace = value.get("recent_frames")
    result["recent_frames"] = [_safe_frame_metadata(row) for row in trace[-32:]
                               if isinstance(row, dict)] if isinstance(trace, (list, tuple)) else []
    return result


class _SourceCadence:
    """Choose arrival frames against source-time slots, never a host poll phase.

    At 60 Hz, nominally every second source frame supplies a 30 Hz observation.
    Up to one millisecond of timestamp jitter may arrive just before a slot.
    The selected frame retains its genuine timestamp; this tolerance does not
    relax freshness, history-gap, or input-lease checks.
    """

    def __init__(self, period: float):
        self.period = period
        self.tolerance = min(0.001, period / 10)
        self.next_capture: float | None = None

    def select(self, captured_at: float) -> bool:
        if self.next_capture is None:
            self.next_capture = captured_at + self.period
            return True
        if captured_at + self.tolerance < self.next_capture:
            return False
        # A delayed frame fills only one observation. Advance over missed
        # slots instead of publishing multiple observations to catch up.
        slots = max(1, math.floor((captured_at + self.tolerance - self.next_capture)
                                  / self.period) + 1)
        self.next_capture += slots * self.period
        return True


class _HudPreprocessor:
    """One owned preparation job at a time; no source-frame queue or history."""

    def __init__(self, builder):
        self._builder = builder
        self._condition = threading.Condition()
        self._frame = None
        self._future = None
        self._submitted_at = None
        self._stop = False
        self.qos = {}
        self._thread = threading.Thread(target=self._run, name="dawn-hud-preparation", daemon=True)
        self._thread.start()

    def submit(self, pixels):
        with self._condition:
            if self._stop or (self._future is not None and not self._future.done()):
                raise LiveEnvironmentError("HUD preparation already active or closed")
            self._future = Future()
            self._frame = pixels
            self._submitted_at = time.monotonic()
            self._condition.notify()
            return self._future

    def _run(self):
        try:
            self.qos = {"preprocessing_" + key: value
                        for key, value in request_interactive_thread_qos().items()}
        except BaseException as error:
            with self._condition:
                self._stop = True
                self._frame = None
                if self._future is not None and not self._future.done():
                    self._future.set_exception(error)
            return
        while True:
            with self._condition:
                while self._frame is None and not self._stop:
                    self._condition.wait()
                if self._stop:
                    return
                pixels, future, submitted_at = self._frame, self._future, self._submitted_at
                self._frame = None
            try:
                started = time.monotonic()
                cpu_started = time.thread_time_ns()
                prepared = self._builder.prepare_frame(pixels)
                cpu = (time.thread_time_ns() - cpu_started) / 1_000_000_000
                future.set_result((prepared, started, time.monotonic(), cpu, submitted_at))
            except BaseException as error:
                future.set_exception(error)
            finally:
                pixels = None

    def close(self):
        with self._condition:
            self._stop = True
            if self._frame is not None:
                self._frame = None
                if not self._future.done():
                    self._future.set_exception(LiveEnvironmentError("HUD preparation closed"))
            self._condition.notify()
        self._thread.join(timeout=1.0)
        if self._thread.is_alive():
            raise LiveEnvironmentError("HUD preparation did not stop")


class RaceCapture:
    """Continuous perception/history worker, separate from policy decisions.

    Source arrivals drive sampling; intervening source frames are discarded
    until the next 30 Hz source-time slot, avoiding a second host polling
    phase. Invalid processed screens invalidate history even if overwritten
    before the actor reads them. Only the newest prepared observation is
    retained. The optional fresh-head profile instead processes every native
    arrival and selects history by source time at timing.history_hz. Thus the
    actor can use intervening native frames without shortening its history.
    Source errors are latched rather than converted to frames.
    """

    def __init__(self, source, vision, calibration: HudCalibration,
                 timing: TimingConfig | None = None, *, diagnostic_trace: bool = False):
        self.source, self.vision = source, vision
        self.timing = timing or TimingConfig()
        if self.timing.history_hz is None:
            self.builder = HudObservationBuilder(calibration)
        else:
            from .hud_observations import FreshHeadHudObservationBuilder
            self.builder = FreshHeadHudObservationBuilder(calibration, history_hz=self.timing.history_hz)
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._latest = None
        self._error: BaseException | None = None
        self._generation = 0
        self._invalidations = 0
        self._reset = True
        self._last_sequence = -1
        self._last_capture = -1.0
        self._last_processed_capture: float | None = None
        self._last_gameplay_capture: float | None = None
        self._metrics = deque(maxlen=18000)
        self._recent_frames = deque(maxlen=32)
        self.recent_unknowns: tuple[RaceSnapshot, ...] = ()
        self._diagnostic_frames = deque(maxlen=8192) if diagnostic_trace else None
        self._diagnostic_frame_total = 0
        self._thread_qos: dict[str, int] = {}
        self._progress = ("starting", time.monotonic(), None)
        self._preprocessor = _HudPreprocessor(self.builder)
        self._thread = threading.Thread(target=self._run, name="dawn-race-perception", daemon=True)
        try:
            self._thread.start()
        except BaseException:
            self._preprocessor.close()
            raise

    def _run(self):
        period = 1.0 / self.timing.capture_hz
        cadence = _SourceCadence(period)
        previous_gameplay = False
        try:
            self._thread_qos = {"capture_" + key: value
                                for key, value in request_interactive_thread_qos().items()}
            while not self._stop.is_set():
                self._progress = ("source_read", time.monotonic(), None)
                frame = self.source.read_latest(period)
                now = time.monotonic()
                if frame is None:
                    # Real transports block awaiting a publication. Also bound
                    # idle polling for adapters that return immediately.
                    self._progress = ("source_idle", now, None)
                    self._stop.wait(min(0.001, period))
                    continue
                frame_progress = {"sequence_id": frame.sequence_id,
                                  **{name: getattr(frame, name, None) for name in _CAPTURE_SOURCE_FIELDS}}
                self._progress = ("source_frame", now, frame_progress)
                if (type(frame.sequence_id) is not int or frame.sequence_id <= self._last_sequence
                        or not math.isfinite(frame.captured_at)
                        or not math.isfinite(frame.received_at)
                        or not 0 <= frame.captured_at <= frame.received_at <= now
                        or frame.captured_at <= self._last_capture):
                    raise LiveEnvironmentError("nonmonotonic or incompatible source frame provenance")
                source_gap = (self._last_capture >= 0 and
                              frame.captured_at - self._last_capture > self.timing.max_history_gap_seconds)
                self._last_sequence, self._last_capture = frame.sequence_id, frame.captured_at
                if self.timing.history_hz is None and not cadence.select(frame.captured_at):
                    self._stop.wait(min(0.001, period))
                    continue
                processed_gap = (self._last_processed_capture is not None and
                                 frame.captured_at - self._last_processed_capture
                                 > self.timing.max_history_gap_seconds)
                self._last_processed_capture = frame.captured_at
                # When native C/NEON preprocessing is active (~0.20 ms), run
                # recognition (~0.09 ms) and preparation inline to eliminate
                # ~0.5 ms of thread-dispatch/Future overhead and GIL ping-pong.
                use_inline_native = getattr(self.builder, "_native_prep", None) is not None
                preparation = None
                if not use_inline_native:
                    self._progress = ("preparation_submit", time.monotonic(), frame_progress)
                    preparation = self._preprocessor.submit(frame.pixels) if previous_gameplay else None
                recognition_started = time.monotonic()
                self._progress = ("recognition", recognition_started, frame_progress)
                recognition_cpu_started = time.thread_time_ns()
                reading = self.vision.analyze(frame.pixels)
                recognition_cpu = (time.thread_time_ns() - recognition_cpu_started) / 1_000_000_000
                recognition_completed = time.monotonic()
                previous_gameplay = reading.state == "gameplay"
                if not use_inline_native and previous_gameplay and preparation is None:
                    self._progress = ("preparation_submit", time.monotonic(), frame_progress)
                    preparation = self._preprocessor.submit(frame.pixels)
                history_cpu_started = time.thread_time_ns()
                # Only publication/state transitions hold the consumer lock.
                # The sole capture worker owns the expensive HUD builder.
                self._progress = ("state_update", time.monotonic(), frame_progress)
                with self._condition:
                    images, valid_frames = None, 0
                    if source_gap or processed_gap or reading.state not in {"gameplay", "terminal"}:
                        self._invalidations += 1
                    if reading.state == "gameplay":
                        gap = (self._last_gameplay_capture is not None and
                               frame.captured_at - self._last_gameplay_capture > self.timing.max_history_gap_seconds)
                        if self._reset or gap:
                            self._generation += 1
                            operation = self.builder.reset_prepared
                        else:
                            operation = self.builder.append_prepared
                    else:
                        self._generation += 1
                        self._reset = True
                        self._last_gameplay_capture = None
                    generation = self._generation
                    if (self._latest is not None and
                            (self._latest.generation != generation or
                             self._latest.invalidations != self._invalidations)):
                        self._latest = None
                preprocessing_started = preprocessing_completed = preprocessing_cpu = None
                preprocessing_submitted = preprocessing_wait_started = preprocessing_returned = None
                if use_inline_native and reading.state == "gameplay":
                    preprocessing_submitted = time.monotonic()
                    preprocessing_started = preprocessing_submitted
                    prep_cpu0 = time.thread_time_ns()
                    prepared = self.builder.prepare_frame(frame.pixels)
                    preprocessing_cpu = (time.thread_time_ns() - prep_cpu0) / 1_000_000_000
                    preprocessing_completed = time.monotonic()
                    preprocessing_wait_started = preprocessing_completed
                    preprocessing_returned = preprocessing_completed
                elif preparation is not None:
                    preprocessing_wait_started = time.monotonic()
                    self._progress = ("preparation_wait", preprocessing_wait_started, frame_progress)
                    (prepared, preprocessing_started, preprocessing_completed,
                     preprocessing_cpu, preprocessing_submitted) = preparation.result()
                    preprocessing_returned = time.monotonic()
                if reading.state == "gameplay":
                    self._progress = ("history", time.monotonic(), frame_progress)
                    images = operation(prepared, timestamp_seconds=frame.captured_at,
                                       sequence_id=frame.sequence_id)
                    valid_frames = self.builder.valid_frames
                history_cpu = (time.thread_time_ns() - history_cpu_started) / 1_000_000_000
                history_completed = time.monotonic()
                self._progress = ("publication", history_completed, frame_progress)
                with self._condition:
                    # invalidate() may run while building. Never publish a frame
                    # across that boundary; the next frame resets real history.
                    if generation != self._generation:
                        continue
                    if reading.state == "gameplay":
                        self._last_gameplay_capture = frame.captured_at
                        self._reset = False
                    published = time.monotonic()
                    self._latest = RaceSnapshot(images, reading, frame.captured_at, frame.received_at,
                                                frame.sequence_id, self._generation, valid_frames, published,
                                                self._invalidations,
                                                self.builder.timestamps if images is not None else (),
                                                self.builder.sequence_ids if images is not None else (),
                                                _diagnostic_pixels(frame.pixels),
                                                getattr(frame, "decoded_at", None),
                                                getattr(frame, "shared_published_at", None),
                                                getattr(frame, "shared_taken_at", None),
                                                recognition_started, recognition_completed, history_completed,
                                                getattr(frame, "clock_offset_drift_seconds", None),
                                                recognition_cpu, history_cpu,
                                                preprocessing_started, preprocessing_completed, preprocessing_cpu,
                                                preprocessing_submitted, preprocessing_wait_started, preprocessing_returned,
                                                getattr(frame, "grpc_deserialize_started_at", None),
                                                getattr(frame, "grpc_deserialize_completed_at", None),
                                                getattr(frame, "grpc_deserialize_cpu_seconds", None),
                                                getattr(frame, "grpc_next_started_at", None),
                                                getattr(frame, "grpc_iterator_returned_at", None))
                    stages = (frame.received_at, self._latest.decoded_at,
                              self._latest.shared_published_at, self._latest.shared_taken_at,
                              recognition_started, recognition_completed, history_completed, published)
                    self._metrics.append((frame.captured_at, published, reading.state, stages,
                                          (recognition_cpu, history_cpu),
                                          (preprocessing_started, preprocessing_completed, preprocessing_cpu),
                                          (preprocessing_submitted, preprocessing_wait_started, preprocessing_returned),
                                          (self._latest.grpc_deserialize_started_at,
                                           self._latest.grpc_deserialize_completed_at,
                                           self._latest.grpc_deserialize_cpu_seconds,
                                           self._latest.grpc_next_started_at,
                                           self._latest.grpc_iterator_returned_at)))
                    if reading.state == "unknown":
                        self.recent_unknowns = (*self.recent_unknowns[-1:], self._latest)
                    metadata = _snapshot_metadata(self._latest)
                    self._recent_frames.append(metadata)
                    if self._diagnostic_frames is not None:
                        self._diagnostic_frames.append(metadata)
                        self._diagnostic_frame_total += 1
                    self._condition.notify_all()
            self._progress = ("closed", time.monotonic(), None)
        except BaseException as exc:
            # Keep the last entered stage and frame when an operation fails.
            with self._condition:
                self._error = exc
                self._condition.notify_all()

    def invalidate(self):
        with self._condition:
            self._generation += 1
            self._invalidations += 1
            self._reset = True
            self._latest = None
            self._last_gameplay_capture = None

    def latest(self, *, after_sequence: int = -1, timeout: float = 0.25) -> RaceSnapshot:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                if self._error is not None:
                    raise LiveEnvironmentError("continuous race perception failed") from self._error
                if self._stop.is_set():
                    raise LiveEnvironmentError("race capture is closed")
                sample = self._latest
                if sample is not None and sample.sequence_id > after_sequence:
                    return sample
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise LiveTimingError("continuous frame stream timed out")
                self._condition.wait(remaining)

    def metrics(self, *, started_at: float | None = None, ended_at: float | None = None) -> dict:
        with self._condition:
            rows = list(self._metrics)
        if started_at is not None:
            rows = [row for row in rows if row[0] >= started_at]
        if ended_at is not None:
            rows = [row for row in rows if row[0] <= ended_at]
        result = {"observations_processed": len(rows), **self._thread_qos, **self._preprocessor.qos}
        if len(rows) >= 2 and rows[-1][0] > rows[0][0]:
            result["observed_source_hz"] = (len(rows) - 1) / (rows[-1][0] - rows[0][0])
            intervals = np.diff([row[0] for row in rows]) * 1000
            result["source_interval_p95_ms"] = float(np.percentile(intervals, 95))
            result["source_interval_max_ms"] = float(np.max(intervals))
        if rows:
            ages = np.array([(row[1] - row[0]) * 1000 for row in rows])
            result.update({f"publication_age_{p}_ms": float(np.percentile(ages, q))
                           for p, q in (("p50", 50), ("p95", 95), ("p99", 99))})
            names = ("source_to_receipt", "decode", "shared_publish", "shared_wait_and_take",
                     "consumer_to_recognition", "recognition", "history", "publication")
            for index, name in enumerate(names):
                durations = []
                for row in rows:
                    times = (row[0], *row[3])
                    a, b = times[index:index+2]
                    if a is not None and b is not None and b >= a:
                        durations.append((b-a)*1000)
                if durations:
                    result.update({f"{name}_{p}_ms": float(np.percentile(durations, q))
                                   for p, q in (("p50", 50), ("p95", 95), ("p99", 99))})
            for index, name in enumerate(("recognition", "history")):
                cpu = [row[4][index] * 1000 for row in rows]
                non_cpu = [max(0.0, (row[3][index + 5] - row[3][index + 4]) * 1000 - elapsed)
                           for row, elapsed in zip(rows, cpu)]
                # Wall minus thread CPU includes descheduling and waits; it
                # does not identify GIL contention or scheduler cause alone.
                for suffix, samples in (("cpu", cpu), ("non_cpu", non_cpu)):
                    result.update({f"{name}_{suffix}_{p}_ms": float(np.percentile(samples, q))
                                   for p, q in (("p50", 50), ("p95", 95), ("p99", 99))})
            preparation = [row[5] for row in rows if row[5][0] is not None]
            if preparation:
                for name, samples in (
                        ("preprocessing", [(end-start)*1000 for start, end, cpu in preparation]),
                        ("preprocessing_cpu", [cpu*1000 for start, end, cpu in preparation])):
                    result.update({f"{name}_{p}_ms": float(np.percentile(samples, q))
                                   for p, q in (("p50", 50), ("p95", 95), ("p99", 99))})
            # These boundaries distinguish worker dispatch, actual preparation,
            # and waiting for its result. Completion-to-return also includes
            # useful recognition running concurrently; it is not a scheduler
            # delay measurement or evidence of GIL contention by itself.
            preparation_stages = [
                (row[6][0], row[5][0], row[5][1], row[6][1], row[6][2])
                for row in rows if len(row) > 6 and row[6][0] is not None
            ]
            for name, start_index, end_index in (
                    ("preprocessing_dispatch", 0, 1),
                    ("preprocessing_future_wait", 3, 4),
                    ("preprocessing_completion_to_return", 2, 4),
                    ("preprocessing_submit_to_return", 0, 4)):
                samples = [(times[end_index] - times[start_index]) * 1000
                           for times in preparation_stages
                           if (times[start_index] is not None and times[end_index] is not None
                               and times[end_index] >= times[start_index])]
                if samples:
                    result.update({f"{name}_{p}_ms": float(np.percentile(samples, q))
                                   for p, q in (("p50", 50), ("p95", 95), ("p99", 99))})
                    result[f"{name}_max_ms"] = max(samples)
            # The callback starts only once Python executes it. Its timestamp
            # is not network arrival and cannot exclude an earlier scheduler
            # or GIL wait. Source ages retain the original clock mapping.
            grpc_stages = [
                (row[0], row[7][0], row[7][1], row[7][4], row[3][0], row[7][3], row[7][2])
                for row in rows if len(row) > 7
            ]
            for name, start_index, end_index in (
                    ("source_to_grpc_deserialize", 0, 1),
                    ("grpc_deserialize", 1, 2),
                    ("grpc_deserialize_to_iterator", 2, 3),
                    ("grpc_iterator_to_receipt", 3, 4),
                    ("grpc_next_wait", 5, 3)):
                samples = [(times[end_index] - times[start_index]) * 1000
                           for times in grpc_stages
                           if (times[start_index] is not None and times[end_index] is not None
                               and times[end_index] >= times[start_index])]
                if samples:
                    result.update({f"{name}_{p}_ms": float(np.percentile(samples, q))
                                   for p, q in (("p50", 50), ("p95", 95), ("p99", 99))})
                    result[f"{name}_max_ms"] = max(samples)
            grpc_cpu = [times[6] * 1000 for times in grpc_stages
                        if times[6] is not None and times[6] >= 0]
            if grpc_cpu:
                result.update({f"grpc_deserialize_cpu_{p}_ms": float(np.percentile(grpc_cpu, q))
                               for p, q in (("p50", 50), ("p95", 95), ("p99", 99))})
                result["grpc_deserialize_cpu_max_ms"] = max(grpc_cpu)
        return result

    def reset_metrics(self):
        with self._condition:
            self._metrics.clear()

    def recent_metadata(self) -> list[dict]:
        """Latest bounded frame trace, including frames after the last good action."""
        if not self._condition.acquire(timeout=0.005):
            raise LiveEnvironmentError("recent frame metadata lock is unavailable")
        try:
            return [_safe_frame_metadata(row) for row in self._recent_frames]
        finally:
            self._condition.release()

    def pending_metadata(self) -> dict:
        """Current worker stage, including work that has not published a frame.

        The worker replaces one tuple and never mutates its per-frame numeric
        metadata. Reading that reference needs no perception/producer lock.
        Transport diagnostics are requested only here, outside the hot path;
        they contain local worker state rather than a device RPC.
        """
        stage, entered_at, frame = self._progress
        observed_at = time.monotonic()
        source_progress = None
        try:
            diagnostics = getattr(self.source, "diagnostics", None)
            source = diagnostics() if callable(diagnostics) else None
            if isinstance(source, dict):
                source_progress = source.get("receive_progress")
        except Exception:
            pass
        return _safe_capture_progress({
            "stage": stage, "entered_at": entered_at, "observed_at": observed_at, "frame": frame,
            "worker_error": self._error is not None, "stop_requested": self._stop.is_set(),
            "source_progress": source_progress,
        })

    def diagnostic_trace_snapshot(self):
        """Full bounded scalar observation trace, for explicit post-halt export."""
        if self._diagnostic_frames is None:
            return None
        if not self._condition.acquire(timeout=0.005):
            return {"available": False, "reason": "perception_trace_lock_busy"}
        try:
            rows = list(self._diagnostic_frames)
            total = self._diagnostic_frame_total
        finally:
            self._condition.release()
        return {"schema_version": 1, "available": True, "capacity": 8192,
                "total_recorded": total, "overwritten": max(0, total - len(rows)),
                "entries": [_safe_frame_metadata(row) for row in rows]}

    def close(self):
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        self._thread.join(timeout=1.0)
        try:
            if self._thread.is_alive():
                raise LiveEnvironmentError("frame source did not honor read timeout on close")
        finally:
            self._preprocessor.close()


class LiveRaceEnv:
    """A race episode with fixed-rate held actions and verified lifecycle.

    The backend must implement continuous read_latest, acknowledged apply,
    release, menu-only tap and close. The receipt means scheduled, not proof
    of the instant the game applied input. Ambiguous frames or input failures
    abort collection rather than producing invented reward transitions.
    """

    def __init__(self, transport, vision, reward, calibration: HudCalibration,
                 *, timing: TimingConfig | None = None, config: LiveEnvConfig | None = None,
                 controls: RaceControls | None = None, transport_factory=None, visual_reward=None,
                 trajectory_evidence_config=None):
        if transport_factory is not None and not callable(transport_factory):
            raise TypeError("transport_factory must be callable")
        self.transport, self.reward = transport, reward
        self.visual_reward = visual_reward
        if (getattr(reward, "version", 1) !=
                getattr(getattr(visual_reward, "config", None), "driving_reward_version", 1)):
            raise ValueError("progress and visual driving reward versions must agree")
        self._visual_worker = None
        self._trajectory_evidence = None
        if trajectory_evidence_config is not None:
            from .trajectory_evidence import TrajectoryEvidenceConfig, TrajectoryEvidenceRecorder
            evidence_config = (TrajectoryEvidenceConfig(**trajectory_evidence_config)
                               if isinstance(trajectory_evidence_config, dict) else trajectory_evidence_config)
            if not isinstance(evidence_config, TrajectoryEvidenceConfig):
                raise TypeError("trajectory_evidence_config must be a validated configuration")
            if evidence_config.enabled:
                self._trajectory_evidence = TrajectoryEvidenceRecorder(evidence_config)
        self._trajectory_record_times = deque(maxlen=2048)
        self._trajectory_record_errors = 0
        self._transport_factory = transport_factory
        self._vision, self._calibration = vision, calibration
        self.timing, self.config = timing or TimingConfig(), config or LiveEnvConfig()
        self.controls = controls or RaceControls()
        self.capture = RaceCapture(transport, vision, calibration, self.timing,
                                   diagnostic_trace=self.config.diagnostic_trace)
        self._decision: RaceSnapshot | None = None
        self._episode = 0
        self._stream_epoch = 0
        self._episode_started = 0.0
        self._next_tick = 0.0
        self._halted = False
        self._closed = False
        self._closing = False
        self._close_release_attempted = False
        self._close_release_failed = False
        self._clock_renewal_pending = False
        self._stream_retired = False
        self._actions = deque(maxlen=12000)
        self._last_outcome_capture = None
        self._held_action = HCRAction.COAST
        self._held_until = 0.0
        self._lease_expirations: int | None = None
        self._failure_diagnostics: dict | None = None
        self._failure_frames = None
        self._diagnostic_export_ready = False
        self._selection_trace = deque(maxlen=8192) if self.config.diagnostic_trace else None
        self._selection_trace_total = 0

    def _info(self, sample: RaceSnapshot) -> dict:
        return {"episode_id": self._episode, "source_sequence_id": sample.sequence_id,
                "stream_epoch": getattr(self, "_stream_epoch", 0),
                "observation_captured_at": sample.captured_at,
                "observation_generation": sample.generation,
                "history_invalidations": sample.invalidations,
                "history_valid_frames": sample.valid_frames,
                **({"history_frame_timestamps": sample.frame_timestamps,
                    "history_frame_sequence_ids": sample.frame_sequence_ids}
                   if sample.frame_timestamps else {}),
                "max_frame_age_seconds": self.timing.max_frame_age_seconds,
                "distance_m": sample.reading.distance_m,
                "game_state": sample.reading.state,
                "terminal_reason": sample.reading.terminal_reason}

    def _reward_info(self, sample: RaceSnapshot) -> dict:
        return {
            # Rejected candidate readings are not measurements.
            "raw_distance_m": sample.reading.distance_m,
            "distance_m": (sample.reading.distance_m
                           if sample.reading.confidence >= getattr(self.reward, "min_confidence", 0.9)
                           else None),
            "distance_confidence": sample.reading.confidence,
            "reward_deferred": bool(getattr(self.reward, "deferred", False)),
            "reward_deferred_seconds": float(getattr(self.reward, "deferred_seconds", 0.0)),
            **getattr(self, "_visual_reward_info", {}),
        }

    def _advance_reward(self, sample: RaceSnapshot, *, prepared_measurement=None, action: int | None = None) -> float:
        if prepared_measurement is not None:
            self.visual_reward.validate_prepared(prepared_measurement, sample.diagnostic_pixels,
                (sample.captured_at, sample.sequence_id, self._episode,
                 self._stream_epoch, sample.generation, sample.invalidations))
        shaper = getattr(self, "visual_reward", None)
        version = getattr(self.reward, "version", 1)
        if version != getattr(getattr(shaper, "config", None), "driving_reward_version", 1):
            raise LiveEnvironmentError("progress and visual driving reward versions must agree")
        if version == 2:
            context = (self._episode, self._stream_epoch, sample.generation, sample.invalidations)
            previous = shaper._context
            contiguous = (previous is None or (context == previous
                          and shaper._sequence is not None and sample.sequence_id > shaper._sequence))
            base = float(self.reward.advance(sample.reading, sample.captured_at, contiguous=contiguous))
        else:
            base = float(self.reward.advance(sample.reading, sample.captured_at))
        self._visual_reward_info = {}
        if shaper is None:
            return base
        minimum = getattr(self.reward, "min_confidence", 0.9)
        reading = sample.reading
        measured_distance = reading.distance_m if reading.confidence >= minimum else None
        extra = shaper.observe(
            sample.diagnostic_pixels, state=reading.state, timestamp=sample.captured_at,
            sequence_id=sample.sequence_id, episode_id=self._episode,
            stream_epoch=self._stream_epoch, generation=sample.generation,
            invalidations=sample.invalidations, distance_m=measured_distance,
            progress_deferred=bool(getattr(self.reward, "deferred", False)),
            state_confident=getattr(reading, "state_confidence", 0.0) >= minimum,
            action=action,
            **({'new_progress_m': self.reward.last_info['progress_new_max_m']} if version == 2 else {}),
            **({'prepared_measurement': prepared_measurement} if prepared_measurement is not None else {}))
        terminal = self.reward.terminal_penalty if reading.state == "terminal" else 0.0
        self._visual_reward_info = {**shaper.last_info,
                                    **(self.reward.last_info if version == 2 else {}),
                                    "reward_progress": base-terminal,
                                    "reward_terminal": terminal}
        return base+extra

    def _fresh(self, sample, *, limit=None):
        age = time.monotonic() - sample.captured_at
        if not 0 <= age < (limit or self.timing.max_frame_age_seconds):
            raise LiveTimingError(
                f"source image is stale: age={age * 1000:.1f}ms, "
                f"limit={(limit or self.timing.max_frame_age_seconds) * 1000:.1f}ms")

    def _release(self):
        receipt = self.transport.release()
        self._held_action, self._held_until = HCRAction.COAST, 0.0
        return receipt

    def _menu_tap(self, point, sample):
        self._release()
        self.transport.tap(*point)
        completed_at = time.monotonic()
        deadline = completed_at + self.config.frame_timeout_seconds
        after_sequence = sample.sequence_id
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LiveEnvironmentError("menu transition has no fresh post-command observation")
            following = self.capture.latest(after_sequence=after_sequence, timeout=remaining)
            if following.captured_at > completed_at:
                return following
            # A new sequence alone does not establish that the image was made
            # after the command; buffered pre-command frames cannot confirm it.
            after_sequence = following.sequence_id

    def reset(self):
        if self._closed or self._closing:
            raise LiveEnvironmentError("environment is closed")
        deadline = time.monotonic() + self.config.reset_timeout_seconds
        if not self._stream_retired:
            self._release()
        # Previous collection export is the caller's stopped-boundary work.
        # Allocate a fresh bounded recorder before starting the next episode;
        # a new epoch alone must never silently reset an in-flight archive.
        evidence = getattr(self, "_trajectory_evidence", None)
        if evidence is not None:
            self._trajectory_evidence = type(evidence)(evidence.config)
            self._trajectory_record_times.clear()
            self._trajectory_record_errors = 0
        if self._transport_factory is not None and self._episode:
            self._renew_episode_stream(deadline)
        self._lease_expirations = None
        self._decision = None
        self.capture.invalidate()
        if time.monotonic() >= deadline:
            raise LiveEnvironmentError("reset deadline reached before new gameplay")
        sample = self.capture.latest(timeout=self.config.frame_timeout_seconds)
        last_command_state = None
        started_by_reset = False
        terminal_continue_attempts = 0
        terminal_continue_last_at = None
        menu_start_attempts = 0
        menu_start_last_at = None
        revive_dismissed = False
        while time.monotonic() < deadline:
            self._fresh(sample, limit=self.config.frame_timeout_seconds)
            state = sample.reading.state
            state_key = (state, sample.reading.terminal_reason)
            if state == "gameplay":
                distance = sample.reading.distance_m
                if started_by_reset and (distance is None or sample.reading.confidence < getattr(self.reward, 'min_confidence', .9)):
                    # Gameplay anchors can appear before the distance glyphs finish fading in.
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    sample = self.capture.latest(after_sequence=sample.sequence_id,
                                                 timeout=min(remaining, self.config.frame_timeout_seconds))
                    continue
                if distance is None:
                    raise LiveEnvironmentError("race distance is unreadable at reset")
                if started_by_reset and 0 <= distance <= self.config.max_initial_distance_m:
                    if sample.valid_frames == 4 and sample.images is not None:
                        self._fresh(sample)
                        self.reward.reset(sample.reading, sample.captured_at)
                        self._episode += 1
                        if getattr(self, "visual_reward", None) is not None:
                            self.visual_reward.reset()
                        self._visual_reward_info = {}
                        self._episode_started = time.monotonic()
                        # Phase-lock the 20 Hz control grid to the 60 Hz source frame
                        # publication phase when the reset frame just arrived, avoiding
                        # a 16.67 ms phase offset on every subsequent decision.
                        period = 1.0 / self.timing.control_hz
                        anchor_pub = sample.published_at
                        if (self.timing.capture_hz >= 2.0 * self.timing.control_hz
                                and 0.0 <= self._episode_started - anchor_pub <= (1.0 / self.timing.capture_hz)
                                and anchor_pub + period > self._episode_started + 0.002):
                            self._next_tick = anchor_pub + period
                        else:
                            self._next_tick = self._episode_started + period
                        self._decision, self._halted = sample, False
                        self._actions.clear()
                        self._last_outcome_capture = None
                        self.capture.reset_metrics()
                        info = self._info(sample)
                        info["reward_baseline"] = {
                            "distance_m": sample.reading.distance_m,
                            "confidence": sample.reading.confidence,
                            "state_confidence": sample.reading.state_confidence,
                            "captured_at": sample.captured_at,
                            "source_sequence_id": sample.sequence_id,
                            "stream_epoch": self._stream_epoch,
                            "observation_generation": sample.generation,
                            "history_invalidations": sample.invalidations,
                        }
                        return self._copy_images(sample), info
                elif last_command_state != state_key:
                    last_command_state = state_key
                    sample = self._menu_tap(self.controls.pause, sample)
                    continue
            elif state in {"menu", "promotion", "paused", "terminal", "bonus"}:
                revive_prompt = (state == "terminal" and sample.reading.terminal_reason in
                                 {"revive_prompt", "revive_prompt_obscured"})
                ordinary_terminal = state == "terminal" and not revive_prompt
                if revive_prompt:
                    # Recognition of the modal body is terminal evidence, not
                    # evidence that its close control is visible. Wait within
                    # the same reset deadline and never retry an ignored X.
                    should_tap = (sample.reading.terminal_reason == "revive_prompt"
                                  and not revive_dismissed)
                elif ordinary_terminal:
                    # Results may be recognized before their counting animation
                    # accepts continuation. Retry only this calibrated control,
                    # with a cooldown after its post-command frame. Unknown
                    # interludes never reset this per-reset attempt budget.
                    should_tap = (terminal_continue_attempts < 5 and
                                  (terminal_continue_last_at is None or
                                   time.monotonic() - terminal_continue_last_at >= 1.0))
                elif state == "menu":
                    # Garage/menu screens can require two taps on START (focus
                    # then launch). Retry boundedly with a short cooldown.
                    should_tap = (menu_start_attempts < 4 and
                                  (menu_start_last_at is None or
                                   time.monotonic() - menu_start_last_at >= 0.8))
                else:
                    should_tap = last_command_state != state_key
                if should_tap:
                    point = {"menu": self.controls.start, "promotion": self.controls.start_regular,
                             "paused": self.controls.restart, "terminal": self.controls.terminal_restart,
                             "bonus": self.controls.bonus_dismiss}[state]
                    if revive_prompt:
                        point = self.controls.revive_dismiss
                    if point is None:
                        raise LiveEnvironmentError(f"{state} reset position has not been calibrated")
                    last_command_state = state_key
                    if ordinary_terminal:
                        terminal_continue_attempts += 1
                    elif state == "menu":
                        menu_start_attempts += 1
                    if revive_prompt:
                        revive_dismissed = True
                    sample = self._menu_tap(point, sample)
                    if ordinary_terminal:
                        terminal_continue_last_at = time.monotonic()
                    elif state == "menu":
                        menu_start_last_at = time.monotonic()
                    started_by_reset = True
                    continue
            else:
                # Unknown loading transitions may settle; no unknown-screen tap.
                last_command_state = None
            sample = self.capture.latest(after_sequence=sample.sequence_id,
                                         timeout=self.config.frame_timeout_seconds)
        raise LiveEnvironmentError("reset did not reach verified zero-distance gameplay")

    def _clock_margin_reached(self, sample):
        # Allow up to 10ms clock drift mid-episode so multi-kilometer races (759m -> 10,000m)
        # are not prematurely truncated at 1ms; stream renewal still runs cleanly between episodes.
        return (self._transport_factory is not None
                and sample.clock_offset_drift_seconds is not None
                and sample.clock_offset_drift_seconds >= 0.010)

    def prepare_optimization(self):
        """Retire a cleanly halted stream before GC and optimizer maintenance.

        The capture reader must not hold the interprocess frame lock when
        learner-wide GC can stop it beyond the producer's lock deadline.
        Callers consume rollout metrics first. No replacement is created here;
        reset creates and verifies it after stopped maintenance finishes.
        """
        if self._closed or self._closing:
            raise LiveEnvironmentError("environment is closed")
        if self._transport_factory is None or self._stream_retired:
            return
        self._release()
        self._renew_episode_stream(time.monotonic() + self.config.reset_timeout_seconds,
                                   retire_only=True)

    def prepare_timing_retry(self):
        """Clear a latched timing failure only after a clean confirmed halt.

        Only an authorized collection retry after a confirmed halt may invoke
        this. Non-timing failures stay latched and continue to block renewal.
        """
        if self._closed or self._closing:
            raise LiveEnvironmentError("environment is closed")
        if not self._halted:
            raise LiveEnvironmentError("timing retry requires a clean confirmed halt")
        latched = self._failure_diagnostics
        if latched is not None:
            if latched.get("failure_kind") != "timing":
                raise LiveEnvironmentError("timing retry cannot clear a non-timing failure")
            self._failure_diagnostics = None
            self._failure_frames = None

    def _verified_stopped_frame(self, capture, deadline):
        verified_after = time.monotonic()
        sample = None
        try:
            sample = capture.latest(timeout=self.config.frame_timeout_seconds)
            while True:
                if time.monotonic() >= deadline:
                    raise LiveEnvironmentError("reset deadline reached while verifying stopped stream")
                self._fresh(sample, limit=self.config.frame_timeout_seconds)
                if sample.captured_at > verified_after:
                    if (sample.reading.state in {"paused", "terminal", "menu", "promotion", "bonus"}
                            and sample.reading.terminal_reason not in {"revive_prompt", "revive_prompt_obscured"}):
                        return sample
                    if (sample.reading.state != "unknown"
                            or sample.reading.terminal_reason in {"revive_prompt", "revive_prompt_obscured"}):
                        raise LiveEnvironmentError("stream renewal requires currently verified stopped gameplay")
                # Unknown transition pixels may settle, but never authorize input
                # or renewal. The fixed original deadline bounds every successor.
                remaining = min(deadline - time.monotonic(), self.config.frame_timeout_seconds)
                if remaining <= 0:
                    raise LiveEnvironmentError("reset deadline reached while verifying stopped stream")
                sample = capture.latest(after_sequence=sample.sequence_id, timeout=remaining)
        except BaseException:
            self._latch_renewal_failure("stopped_frame", sample, capture)
            raise

    def _renew_episode_stream(self, deadline, *, retire_only=False):
        """Start a new source clock/history only at a verified stopped boundary.

        This is planned episode lifecycle, never recovery from a failed stream.
        The old capture remains available through halt and rollout metrics;
        reset replaces it only after those measurements have been consumed.
        A warned stream can be retired before optimization and recreated at
        reset, with independent fresh stopped-frame verification afterward.
        Clock, image-age and lease bounds remain identical in every stream.
        """
        stage, sample, replacement = "boundary_check", None, None
        old_capture, old_transport = self.capture, self.transport
        retired_on_entry = self._stream_retired
        try:
            if not self._halted or self._failure_diagnostics is not None:
                raise LiveEnvironmentError("stream renewal requires a clean confirmed halt")
            if not retired_on_entry:
                # Recheck a fresh source frame after release, rather than
                # trusting the halt flag from an earlier observation.
                stage = "stopped_frame"
                sample = self._verified_stopped_frame(old_capture, deadline)
                stage = "capture_close"
                old_capture.close()
                stage = "transport_close"
                old_transport.close()
            stage = "cleanup_verification"
            # A failure can arrive after the stopped snapshot above. Joining
            # the reader makes its final result stable to inspect.
            if old_capture._error is not None:
                raise LiveEnvironmentError("stream renewal rejected failed capture cleanup")
            diagnostics = getattr(old_transport, "diagnostics", None)
            if not callable(diagnostics):
                raise LiveEnvironmentError("stream renewal cannot verify previous worker cleanup")
            evidence = diagnostics()
            if (not isinstance(evidence, dict) or evidence.get("failure_code") is not None
                    or evidence.get("closed") is not True
                    or evidence.get("stop_requested") is not True
                    or evidence.get("bridge_alive") is not False
                    or evidence.get("guardian_alive") is not False):
                raise LiveEnvironmentError("stream renewal rejected failed or incomplete worker cleanup")
            self._stream_retired = True
            self._clock_renewal_pending = False
            self._decision = None
            if retire_only:
                return
            stage = "reset_budget"
            if time.monotonic() >= deadline:
                raise LiveEnvironmentError("reset deadline reached before stream creation")
            stage = "transport_create"
            replacement = self._transport_factory()
            if replacement is old_transport:
                raise LiveEnvironmentError("stream factory must create a new transport")
            # Own the replacement before starting its reader so constructor
            # failure still reaches normal environment cleanup.
            self.transport = replacement
            self._stream_retired = False
            stage = "reset_budget"
            if time.monotonic() >= deadline:
                raise LiveEnvironmentError("reset deadline reached during stream creation")
            stage = "capture_create"
            self.capture = RaceCapture(replacement, self._vision, self._calibration, self.timing,
                                       diagnostic_trace=self.config.diagnostic_trace)
            if retired_on_entry:
                # Optimization ran without a source clock. A new release ACK
                # and genuine stopped frame must precede any reset UI action.
                stage = "stopped_frame"
                self._release()
                sample = self._verified_stopped_frame(self.capture, deadline)
            self._halted = False
        except BaseException:
            self._latch_renewal_failure(stage, sample, old_capture)
            if replacement is not None:
                try:
                    replacement.close()
                except BaseException:
                    # Retain the original stage; normal cleanup separately
                    # reports whether this owned replacement can be closed.
                    pass
            raise
        self._stream_epoch += 1

    def _latch_renewal_failure(self, stage, sample, capture):
        if self._failure_diagnostics is not None:
            return  # Never replace an earlier gameplay/transport failure.
        self._latch_failure_frames(current=sample)
        try:
            record = {"failure_latched": True, "failure_kind": "stream_renewal",
                      "renewal_stage": stage, "failed_at": time.monotonic(),
                      "episode_id": self._episode, "stream_epoch": self._stream_epoch,
                      "current": _snapshot_metadata(sample), "recent_frames": [],
                      "capture_progress": _pending_capture_metadata(capture)}
            try:
                record["recent_frames"] = capture.recent_metadata()
            except Exception:
                record["diagnostics_unavailable"] = True
            self._failure_diagnostics = sanitize_environment_diagnostics(record)
        except Exception:
            self._failure_diagnostics = {"failure_latched": True, "failure_kind": "stream_renewal",
                                         "renewal_stage": stage, "diagnostics_unavailable": True}

    @staticmethod
    def _copy_images(sample):
        if sample.images is None:
            raise LiveEnvironmentError("gameplay observation is unavailable")
        return {key: value.copy() for key, value in sample.images.items()}

    def prepare_outcome_overlap(self):
        """Warm one pure measurement worker before reset starts gameplay."""
        if (getattr(self, '_visual_worker', None) is None
                and callable(getattr(self.visual_reward, 'measure', None))):
            from .visual_measurement_worker import VisualMeasurementWorker
            self._visual_worker = VisualMeasurementWorker(self.visual_reward)

    def _close_visual_worker(self):
        worker = getattr(self, '_visual_worker', None)
        if worker is not None:
            worker.close()
            self._visual_worker = None

    def step_with_outcome_callback(self, action, callback):
        return self.step(action, outcome_callback=callback)

    def step(self, action, *, outcome_callback=None, release_on_history_loss=False):
        if not isinstance(action, HCRAction):
            raise ValueError("action must be HCRAction")
        previous = self._decision
        if self._closed or self._closing or self._halted or previous is None:
            raise LiveEnvironmentError("reset must establish gameplay before step")
        current = sample = None
        try:
            self._fresh(previous, limit=self.timing.max_action_age_seconds)
            current = self.capture.latest(timeout=self.config.frame_timeout_seconds)
            if current.reading.state == "terminal":
                self._fresh(current)
                if not self._actions:
                    raise LiveEnvironmentError("terminal before any acknowledged episode action")
                if (current.invalidations != previous.invalidations
                        or current.captured_at <= previous.captured_at):
                    raise LiveEnvironmentError("discontinuous terminal before dispatch")
                if self._held_action != HCRAction.COAST and current.captured_at >= self._held_until:
                    raise LiveTimingError("held-action lease expired before terminal observation")
                reward = self._advance_reward(current)
                if not math.isfinite(reward):
                    raise LiveEnvironmentError("nonfinite terminal reward")
                info = {**self._info(current), **self._reward_info(current)}
                self._last_outcome_capture = current.captured_at
                self._decision = None
                self._release()
                # The newly sampled action never ran. The collector extends
                # the preceding transition instead of fabricating a receipt.
                raise TerminalBeforeDispatch(reward, info)
            if current.generation != previous.generation or current.reading.state != "gameplay":
                raise LiveEnvironmentError("screen/history changed while choosing the action")
            # Every action is tied to the observation the policy actually saw.
            dispatched = time.monotonic()
            if dispatched >= self._next_tick:
                raise LiveTimingError(f"policy missed its {self.timing.control_hz:g} Hz action slot")
            prior_lease = self._held_until if self._held_action != HCRAction.COAST else None
            if prior_lease is not None and dispatched >= prior_lease:
                raise LiveTimingError("previous held-action lease expired between decisions")
            expires_at = previous.captured_at + self.timing.max_action_age_seconds
            if action != HCRAction.COAST and expires_at <= self._next_tick:
                raise LiveTimingError("fresh-frame lease cannot cover the next control boundary")
            receipt = self.transport.apply(action, expires_at=expires_at,
                                           source_sequence_id=previous.sequence_id)
            if (not isinstance(receipt, dict) or receipt.get("accepted") is not True
                    or type(receipt.get("applied_action")) is not int
                    or receipt["applied_action"] != int(action)):
                raise LiveEnvironmentError("held input was not acknowledged for the sampled action")
            accepted_at = receipt.get("accepted_at")
            if (isinstance(accepted_at, bool) or not isinstance(accepted_at, (float, int))
                    or not dispatched <= accepted_at <= time.monotonic()
                    or accepted_at >= expires_at):
                raise LiveEnvironmentError("input acknowledgement was invalid or late")
            if prior_lease is not None and accepted_at >= prior_lease:
                raise LiveTimingError("previous held-action lease expired before replacement acknowledgement")
            expirations = receipt.get("lease_expirations")
            if expirations is not None:
                if type(expirations) is not int or expirations < 0:
                    raise LiveEnvironmentError("invalid held-action expiry counter")
                if self._lease_expirations is not None and expirations != self._lease_expirations:
                    raise LiveTimingError("bridge reports an expired held-action lease")
                self._lease_expirations = expirations
            elif self._lease_expirations is not None:
                raise LiveEnvironmentError("held-action expiry counter disappeared")
            self._held_action = action
            self._held_until = expires_at if action != HCRAction.COAST else 0.0
            _wait_until(self._next_tick)
            wake_lateness_ms = max(0.0, time.monotonic() - self._next_tick) * 1000
            self._next_tick += 1.0 / self.timing.control_hz
            outcome_deadline = min(time.monotonic() + self.config.frame_timeout_seconds, self._next_tick)
            if action != HCRAction.COAST:
                outcome_deadline = min(outcome_deadline, expires_at)
            after_sequence = previous.sequence_id
            control_period = 1.0 / self.timing.control_hz
            source_period = 1.0 / self.timing.capture_hz
            phase_lock_active = self.timing.capture_hz >= 2.0 * self.timing.control_hz
            while True:
                remaining = outcome_deadline - time.monotonic()
                if remaining <= 0:
                    raise LiveTimingError("no post-action observation before the control/lease deadline")
                sample = self.capture.latest(after_sequence=after_sequence, timeout=remaining)
                observed_at = time.monotonic()
                # A newer screen supersedes gameplay. Even a timeout ages the fallback frame.
                if (phase_lock_active and sample.reading.state == "gameplay"
                        and sample.generation == previous.generation
                        and sample.invalidations == previous.invalidations
                        and sample.captured_at > accepted_at
                        and observed_at - sample.published_at > 0.65 * source_period
                        and sample.captured_at - previous.captured_at < control_period - 0.5 * source_period):
                    peek_budget = min(0.006, outcome_deadline - observed_at - 0.005)
                    if peek_budget > 0.0005:
                        try:
                            sample = self.capture.latest(after_sequence=sample.sequence_id, timeout=peek_budget)
                        except LiveTimingError:
                            pass
                        observed_at = time.monotonic()
                if observed_at >= outcome_deadline:
                    self._trace_selection(sample, observed_at, accepted_at, outcome_deadline,
                                          expires_at, "deadline_rejected")
                    raise LiveTimingError("no post-action observation before the control/lease deadline")
                age = observed_at - sample.captured_at
                # Visual measurement runs before the collector's unchanged
                # pre-inference freshness check. Reserve processing time by
                # selecting a younger genuine gameplay frame, rather than
                # consuming the entire freshness budget before that work.
                # Terminals skip the estimators and keep the original bound.
                selection_age = self.timing.max_frame_age_seconds
                if getattr(self, "visual_reward", None) is not None and sample.reading.state == "gameplay":
                    selection_age = min(selection_age, self.config.max_visual_selection_age_seconds)
                if (sample.captured_at > accepted_at
                        and 0 <= age < selection_age):
                    if (sample.reading.state == "gameplay"
                            and sample.generation == previous.generation
                            and sample.invalidations == previous.invalidations
                            and sample.valid_frames < 4):
                        # A frozen driver can discard this action and coast while it rebuilds history.
                        if release_on_history_loss and sample.valid_frames == 1:
                            raise GameplayGap(sample, receipt)
                        # A brief source hole below the discontinuity limit
                        # can leave one history target without a real frame.
                        # A later native head may regain four genuine slots.
                        # Wait only inside the ORIGINAL slot/lease deadline;
                        # do not pad history, extend input, or advance reward.
                        self._trace_selection(sample, observed_at, accepted_at, outcome_deadline,
                                              expires_at, "history_wait")
                        after_sequence = sample.sequence_id
                        continue
                    self._trace_selection(sample, observed_at, accepted_at, outcome_deadline,
                                          expires_at, "selected")
                    break
                # A newer sequence can still be in-flight before the command,
                # or too old at this control boundary. Wait for its successor
                # within the ORIGINAL slot/lease deadline; never feed it to
                # inference or extend a held action based on stale pixels.
                self._trace_selection(sample, observed_at, accepted_at, outcome_deadline,
                                      expires_at, "before_ack" if sample.captured_at <= accepted_at
                                      else "negative_age" if age < 0 else "stale")
                after_sequence = sample.sequence_id
            self._fresh(sample)
            if action != HCRAction.COAST and sample.captured_at >= expires_at:
                raise LiveTimingError("held-action lease expired before the outcome observation")
            terminal = sample.reading.state == "terminal"
            if sample.invalidations != previous.invalidations:
                if (sample.reading.state == 'gameplay'
                        and sample.invalidations == previous.invalidations + 1
                        and sample.generation == previous.generation + 1
                        and sample.captured_at - previous.captured_at > self.timing.max_history_gap_seconds):
                    raise GameplayGap(sample, receipt)
                raise LiveEnvironmentError("invalid screen or source gap during an action")
            if not terminal and (sample.reading.state != "gameplay"
                                 or sample.generation != previous.generation or sample.valid_frames != 4):
                raise LiveEnvironmentError("invalid screen or discontinuous history during an action")
            prepared = None
            observation = None
            worker = getattr(self, '_visual_worker', None)
            if (outcome_callback is not None and worker is not None and not terminal
                    and sample.diagnostic_pixels is not None
                    and getattr(sample.reading, 'state_confidence', 0.0)
                    >= getattr(self.reward, 'min_confidence', 0.9)):
                identity = (sample.captured_at, sample.sequence_id, self._episode,
                            self._stream_epoch, sample.generation, sample.invalidations)
                future = worker.submit(sample.diagnostic_pixels, identity)
                observation = self._copy_images(sample)
                # Only a pure forward pass is allowed here. Reward mutation,
                # truncation decisions and categorical RNG remain on the main
                # thread after the exact measurement has been joined.
                outcome_callback(observation, self._info(sample))
                # Bound job lifetime, not model input age or permission to
                # dispatch. Input freshness was checked before actual forward;
                # the existing step guards still reject late next actions.
                # Truncation needs no further action and keeps its real value.
                try:
                    prepared = future.result(timeout=self.config.frame_timeout_seconds)
                except TimeoutError as error:
                    if future.done() and future.exception() is error:
                        raise  # Preserve an estimator's own exception identity.
                    raise LiveTimingError('visual measurement exceeded bounded job wait') from error
            reward = self._advance_reward(sample, action=int(action), **({'prepared_measurement': prepared} if prepared is not None else {}))
            if not math.isfinite(reward):
                raise LiveEnvironmentError("nonfinite live reward")
            clock_renewal = self._clock_margin_reached(sample)
            episode_limit = time.monotonic() - self._episode_started >= self.config.max_episode_seconds
            truncated = not terminal and (episode_limit or clock_renewal)
            self._decision = None if terminal or truncated else sample
            info = {**self._info(sample), "action_accepted": True, "executed_action": int(action),
                    **self._reward_info(sample),
                    "truncation_reason": ("clock_renewal_margin" if truncated and clock_renewal else
                                          "episode_time_limit" if truncated else None),
                    "clock_offset_drift_seconds": sample.clock_offset_drift_seconds,
                    "outcome_age_at_selection_ms": age * 1000,
                    "outcome_selection_to_reward_ms": (time.monotonic()-observed_at)*1000,
                    "action_dispatch_to_ack_ms": (accepted_at-dispatched)*1000,
                    "action_source_sequence_id": previous.sequence_id,
                    "action_lease_expires_at": expires_at, "lease_expirations": expirations,
                    "action_dispatched_at": dispatched,
                    "scheduled_at": accepted_at, "effective_input_at": None,
                    "control_wake_lateness_ms": wake_lateness_ms,
                    "prior_lease_remaining_at_ack_ms": (
                        (prior_lease - accepted_at) * 1000 if prior_lease is not None else None),
                    "source_age_at_schedule_ms": (accepted_at - previous.captured_at) * 1000,
                    "action_interval_ms": ((accepted_at - self._actions[-1][0]) * 1000
                                           if self._actions else None)}
            self._actions.append((accepted_at, info["source_age_at_schedule_ms"], wake_lateness_ms))
            self._last_outcome_capture = sample.captured_at
            if terminal or truncated:
                self._release()
            # A true terminal has zero bootstrap; retain the final gameplay
            # image if the terminal overlay hides all policy inputs.
            if observation is None:
                observation = self._copy_images(previous if terminal else sample)
            self._clock_renewal_pending |= clock_renewal
            if getattr(self, "_trajectory_evidence", None) is not None:
                self._record_trajectory_evidence(sample, action, info)
            return observation, reward, terminal, truncated, info
        except TerminalBeforeDispatch:
            raise
        except BaseException as exc:
            self._latch_step_failure(previous, sample if sample is not None else current, action, exc)
            interrupted_until = self._held_until if self._held_action != HCRAction.COAST else None
            self._decision = None
            release_receipt = self._release()
            if isinstance(exc, GameplayGap):
                exc.release_receipt = release_receipt
                exc.interrupted_until = interrupted_until
            raise

    def _record_trajectory_evidence(self, sample, action, info):
        """Copy a bounded optional crop of the actual selected outcome only.

        This does no image encoding, filesystem work, device access or reward
        inference. Its cost remains inside the unchanged next-action guards.
        Evidence errors do not change learning rows or hide control failures.
        """
        started = time.perf_counter()
        try:
            reading = sample.reading
            self._trajectory_evidence.record(sample.diagnostic_pixels, {
                "captured_at": sample.captured_at,
                "source_sequence_id": sample.sequence_id,
                "stream_epoch": self._stream_epoch,
                "observation_generation": sample.generation,
                "history_invalidations": sample.invalidations,
                "episode_id": self._episode,
                "index": len(self._actions)-1,
                "state": reading.state,
                "state_confidence": getattr(reading, "state_confidence", 0.0),
                "distance_m": None if info.get("reward_deferred") else info.get("distance_m"),
                "distance_confidence": info.get("distance_confidence"),
                "body_angle_deg": info.get("body_angle_deg"),
                "action": int(action),
            })
        except Exception:
            self._trajectory_record_errors += 1
        finally:
            self._trajectory_record_times.append((time.perf_counter()-started)*1000)

    def save_trajectory_evidence(self, directory) -> dict:
        """Encode retained scene pixels after a verified stopped boundary."""
        recorder = getattr(self, "_trajectory_evidence", None)
        if recorder is None:
            return {"available": False, "reason": "trajectory_evidence_disabled"}
        stopped = ((self._halted or self._diagnostic_export_ready)
                   and not self._close_release_failed)
        if not stopped:
            raise LiveEnvironmentError("trajectory evidence export requires confirmed stopped controls")
        return recorder.export(directory, stopped=True)

    def _latch_step_failure(self, previous, current, action, error):
        # Preserve evidence BEFORE release/halt/reset changes the current frame.
        # Diagnostics must never replace the original exception or delay release
        # with device calls, image serialization, or unbounded history copying.
        self._latch_failure_frames(previous=previous, current=current)
        try:
            recent = getattr(self.capture, "recent_metadata", None)
            record = {
                "failure_latched": True, "episode_id": self._episode,
                "failure_kind": ("timing" if isinstance(error, LiveTimingError) else
                                 "environment" if isinstance(error, LiveEnvironmentError) else "external"),
                "failed_at": time.monotonic(), "sampled_action": int(action),
                "held_action": int(self._held_action), "held_until": self._held_until,
                "next_control_tick": self._next_tick,
                "previous": _snapshot_metadata(previous), "current": _snapshot_metadata(current),
                "recent_frames": [],
                "capture_progress": _pending_capture_metadata(self.capture),
            }
            try:
                record["recent_frames"] = recent() if callable(recent) else []
            except Exception:
                record["diagnostics_unavailable"] = True
            self._failure_diagnostics = sanitize_environment_diagnostics(record)
        except Exception:
            self._failure_diagnostics = {"failure_latched": True, "diagnostics_unavailable": True}

    def latch_collection_failure(self, phase, error):
        """Freeze the actor's rejected input before halt replaces its evidence."""
        if self._failure_diagnostics is not None:
            return
        sample = self._decision
        self._latch_step_failure(sample, sample, self._held_action, error)
        self._failure_diagnostics["collection_phase"] = phase
        self._failure_diagnostics["last_visual_measurement_ms"] = getattr(
            self, "_visual_reward_info", {}).get("visual_measurement_ms")

    def diagnostics(self) -> dict:
        """Return an owned, sanitized copy of the latched lifecycle failure."""
        latched = getattr(self, "_failure_diagnostics", None)
        if latched is not None:
            return sanitize_environment_diagnostics(latched)
        return sanitize_environment_diagnostics({
            "failure_latched": False, "previous": _snapshot_metadata(self._decision),
            "recent_frames": self.capture.recent_metadata(),
            "capture_progress": _pending_capture_metadata(self.capture),
        })

    def _trace_selection(self, sample, observed_at, accepted_at, deadline, expires_at, reason):
        """Bounded scalar-only evidence; never alter the decision or its deadline."""
        rows = getattr(self, "_selection_trace", None)
        if rows is None:
            return
        try:
            limit = self.timing.max_frame_age_seconds
            if self.visual_reward is not None and sample.reading.state == "gameplay":
                limit = min(limit, self.config.max_visual_selection_age_seconds)
            rows.append({
                "stream_epoch": self._stream_epoch, "episode_id": self._episode,
                "sequence_id": sample.sequence_id, "captured_at": sample.captured_at,
                "published_at": sample.published_at, "observed_at": observed_at,
                "accepted_at": accepted_at, "age_seconds": observed_at - sample.captured_at,
                "selection_limit_seconds": limit, "outcome_deadline": deadline,
                "next_control_tick": self._next_tick, "action_expires_at": expires_at,
                "valid_frames": sample.valid_frames, "reason": reason,
            })
            self._selection_trace_total += 1
        except Exception:
            pass  # Diagnostic failure cannot change live control behavior.

    def selection_trace_snapshot(self):
        """Export only after collection has halted; no source pixels or credentials."""
        rows = getattr(self, "_selection_trace", None)
        if rows is None:
            return None
        if not self._halted and not self._closed:
            raise LiveEnvironmentError("selection trace export requires halted collection")
        return {"schema_version": 1, "capacity": rows.maxlen,
                "total_recorded": self._selection_trace_total,
                "overwritten": max(0, self._selection_trace_total - len(rows)),
                "entries": [dict(row) for row in rows]}

    def _latch_failure_frames(self, **samples):
        # At most four immutable references; no pixel copies, encoding, device
        # calls or filesystem access can delay pedal release here. Metadata is
        # frozen now because cleanup may replace the visible screen/reading.
        if getattr(self, "_failure_frames", None) is not None:
            return
        retained = []
        try:
            # The source can leave and return to gameplay between two decisions.
            previous, current = samples.get("previous"), samples.get("current")
            if previous is not None and current is not None and "halt_entry" not in samples:
                for i, frame in enumerate(getattr(self.capture, "recent_unknowns", ())):
                    if previous.sequence_id < frame.sequence_id < current.sequence_id:
                        samples[f"unknown_{i}"] = frame
            for role in ("previous", "current", "halt_entry", "halt_menu_frame", "unknown_0", "unknown_1"):
                sample = samples.get(role)
                pixels = getattr(sample, "diagnostic_pixels", None)
                if (isinstance(pixels, np.ndarray) and pixels.dtype == np.uint8
                        and pixels.ndim == 3 and pixels.shape[2] == 3
                        and pixels.flags.owndata and not pixels.flags.writeable
                        and 0 < pixels.nbytes <= _MAX_DIAGNOSTIC_FRAME_BYTES):
                    retained.append((role, _snapshot_metadata(sample), pixels))
        except Exception:
            pass  # Evidence failure can never prevent release or mask the fault.
        self._failure_frames = tuple(retained)

    def save_failure_frames(self, directory) -> dict:
        """Persist retained source pixels only after release and worker cleanup."""
        if not getattr(self, "_diagnostic_export_ready", False):
            raise LiveEnvironmentError("failure images require completed environment cleanup")
        frames = getattr(self, "_failure_frames", None)
        if not frames:
            return {"available": False, "reason": "no_retained_frames"}
        import hashlib
        import json
        from pathlib import Path
        from PIL import Image

        destination = Path(directory)
        destination.mkdir(exist_ok=False)
        report = {"schema_version": 1, "available": True,
                  "scope": "latched_native_source_frames_after_cleanup", "frames": []}
        for role, metadata, pixels in frames:
            path = destination / (role + ".png")
            Image.fromarray(pixels).save(path)
            report["frames"].append({"role": role, "file": path.name,
                                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                     "metadata": metadata})
        (destination / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        return report

    def _latch_halt_failure(self, previous, entry, current, stage, menu_action, menu_frame, started):
        # A later stop/cleanup failure must not erase the original driving or
        # stream-renewal failure. JSON diagnostics contain only bounded metadata,
        # never images, menu coordinates, or arbitrary exception/transport strings.
        if getattr(self, "_failure_diagnostics", None) is not None:
            return
        self._latch_failure_frames(previous=previous, current=current,
                                   halt_entry=entry, halt_menu_frame=menu_frame)
        try:
            record = {
                "failure_latched": True, "failure_kind": "halt", "halt_stage": stage,
                "halt_menu_action": menu_action, "halt_started_at": started,
                "failed_at": time.monotonic(), "episode_id": self._episode,
                "stream_epoch": getattr(self, "_stream_epoch", None),
                "previous": _snapshot_metadata(previous), "halt_entry": _snapshot_metadata(entry),
                "current": _snapshot_metadata(current), "halt_menu_frame": _snapshot_metadata(menu_frame),
                "recent_frames": [],
                "capture_progress": _pending_capture_metadata(self.capture),
            }
            try:
                recent = getattr(self.capture, "recent_metadata", None)
                record["recent_frames"] = recent() if callable(recent) else []
            except Exception:
                record["diagnostics_unavailable"] = True
            self._failure_diagnostics = sanitize_environment_diagnostics(record)
        except Exception:
            self._failure_diagnostics = sanitize_environment_diagnostics({
                "failure_latched": True, "failure_kind": "halt", "halt_stage": stage,
                "halt_menu_action": menu_action, "diagnostics_unavailable": True,
            })

    def halt(self):
        self._halted = False
        previous = self._decision
        entry = sample = menu_frame = None
        stage, menu_action = "release", None
        started = time.monotonic()
        try:
            self._release()
            self._decision = None
            deadline = time.monotonic() + self.config.pause_timeout_seconds
            stage = "initial_frame"
            sample = self.capture.latest(timeout=self.config.frame_timeout_seconds)
            entry = sample
            tapped = False
            revive_dismissed = False
            while time.monotonic() < deadline:
                stage = "freshness"
                self._fresh(sample, limit=self.config.frame_timeout_seconds)
                revive_prompt = (sample.reading.state == "terminal"
                                 and sample.reading.terminal_reason in
                                 {"revive_prompt", "revive_prompt_obscured"})
                if revive_prompt:
                    if sample.reading.terminal_reason == "revive_prompt" and not revive_dismissed:
                        stage = "revive_calibration"
                        if self.controls.revive_dismiss is None:
                            raise LiveEnvironmentError("revive dismissal position has not been calibrated")
                        # A successful click is not dismissal evidence. The menu
                        # adapter waits for a post-command source frame, and this
                        # loop must then recognize a stopped state without revive.
                        revive_dismissed = True
                        stage = menu_action = "revive_dismiss"
                        menu_frame = sample
                        sample = self._menu_tap(self.controls.revive_dismiss, sample)
                        continue
                elif sample.reading.state in {"paused", "terminal", "menu", "promotion", "bonus"}:
                    self._close_visual_worker()
                    self._halted = True
                    self._clock_renewal_pending |= self._clock_margin_reached(sample)
                    return
                if sample.reading.state == "gameplay" and not tapped:
                    stage = menu_action = "pause"
                    menu_frame = sample
                    sample = self._menu_tap(self.controls.pause, sample)
                    tapped = True
                    continue
                stage = "next_frame"
                sample = self.capture.latest(after_sequence=sample.sequence_id,
                                             timeout=self.config.frame_timeout_seconds)
            stage = "timeout"
            raise LiveEnvironmentError("could not verify stopped gameplay; optimizer must not run")
        except BaseException:
            self._latch_halt_failure(previous, entry, sample, stage, menu_action, menu_frame, started)
            raise

    def metrics(self):
        rows = list(self._actions)
        metrics = self.capture.metrics(started_at=rows[0][0] if rows else None,
                                       ended_at=self._last_outcome_capture)
        metrics["stream_epoch"] = getattr(self, "_stream_epoch", 0)
        stats = getattr(self.transport, "stats", None)
        if stats is not None:
            metrics.update({"transport_" + key: value for key, value in stats().items()
                            if isinstance(value, (int, float)) and not isinstance(value, bool)})
        if len(rows) >= 2 and rows[-1][0] > rows[0][0]:
            metrics["scheduled_action_hz"] = (len(rows) - 1) / (rows[-1][0] - rows[0][0])
            intervals = np.diff([row[0] for row in rows]) * 1000
            metrics["action_interval_p95_ms"] = float(np.percentile(intervals, 95))
            metrics["action_interval_p99_ms"] = float(np.percentile(intervals, 99))
            metrics["action_interval_max_ms"] = float(np.max(intervals))
        if rows:
            metrics["source_age_at_schedule_p95_ms"] = float(np.percentile([row[1] for row in rows], 95))
            wake_lateness = [row[2] for row in rows]
            metrics["control_wake_lateness_p95_ms"] = float(np.percentile(wake_lateness, 95))
            metrics["control_wake_lateness_max_ms"] = float(np.max(wake_lateness))
        if getattr(self, "_trajectory_evidence", None) is not None:
            evidence = self._trajectory_evidence.summary()
            metrics["trajectory_evidence"] = evidence
            metrics["trajectory_evidence_record_errors"] = self._trajectory_record_errors
            times = list(self._trajectory_record_times)
            if times:
                metrics["trajectory_evidence_record_p95_ms"] = float(np.percentile(times, 95))
                metrics["trajectory_evidence_record_max_ms"] = max(times)
        return metrics

    def close(self):
        if self._closed:
            return
        self._closing = True
        self._decision = None
        self._diagnostic_export_ready = False
        try:
            # A previous close may already have closed the command channel.
            # Retry unfinished cleanup without attempting RPC on that channel.
            if not self._stream_retired and not self._close_release_attempted:
                self._close_release_attempted = True
                try:
                    self._release()
                except BaseException:
                    # Remember failure without retaining arbitrary RPC text.
                    # Resource exit on a later retry is not a release ACK.
                    self._close_release_failed = True
        finally:
            try:
                self.capture.close()
            finally:
                try:
                    try:
                        self._close_visual_worker()
                    finally:
                        self.transport.close()
                finally:
                    close = getattr(self.capture.vision, "close", None)
                    if close is not None:
                        close()
        if self._close_release_failed:
            raise LiveEnvironmentError("environment cleanup cannot confirm the failed release acknowledgement") from None
        self._closed = True
        self._diagnostic_export_ready = True
