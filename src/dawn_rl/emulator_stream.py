"""Continuous RGB / held-touch backend for an explicit native emulator session.

This module never discovers sessions, endpoints, credentials, or devices. An
integration must explicitly supply a loopback gRPC endpoint and authorization.
This supplies continuous-stream and held-control capabilities absent from the
bound device command. Lifecycle UI operations can use BoundDeviceMenus while
the high-frequency loop remains entirely on this native connection.

One spawned bridge drains streamScreenshot continuously into a single coherent
shared-memory slot. A separate command loop in that process owns pedal state and
expires leases independently of the learner. A second process watches bridge
heartbeats and independently attempts release on bridge loss. Both use bounded
RPC deadlines. Scheduling acknowledgements are NOT proof of effective input;
neither host supervision nor the emulator's touch-expiry bookkeeping proves a
device-side release guarantee during device/host failure.
"""
from __future__ import annotations

import atexit
from collections import deque
import ctypes
from dataclasses import dataclass, field
import json
import math
import mmap
import multiprocessing as mp
import os
import queue
import re
import select
import socket
import tempfile
import threading
import time
from typing import Any

import numpy as np

from .hcr import HCRAction
from .stream_frames import ClockMappingError, ClockSample, SameHostClockMapper
from .thread_runtime import THREAD_QOS_FIELDS, request_interactive_thread_qos


TRANSPORT_FAILURE_CODES = frozenset({
    "bridge_heartbeat_lost", "release_guard_failed", "independent_release_unconfirmed",
    "frame_stream_ended", "frame_stream_failed", "release_guard_heartbeat_lost",
    "bridge_failed", "bridge_release_unconfirmed", "worker_stopped", "unknown_transport_failure",
    "worker_shutdown_unconfirmed",
})

STREAM_FAILURE_STAGES = frozenset({"receive", "decode", "publish"})
STREAM_FAILURE_REASONS = frozenset({
    "geometry_changed", "payload_length_invalid", "rotation_changed", "source_order_invalid",
    "clock_sample_uncertain", "receipt_before_anchor", "clock_offset_changed",
    "source_timestamp_out_of_range", "source_timestamp_invalid", "shared_frame_lock_timeout",
    "grpc_error", "unknown_exception",
})
STREAM_GRPC_STATUSES = frozenset({
    "OK", "CANCELLED", "UNKNOWN", "INVALID_ARGUMENT", "DEADLINE_EXCEEDED", "NOT_FOUND",
    "ALREADY_EXISTS", "PERMISSION_DENIED", "RESOURCE_EXHAUSTED", "FAILED_PRECONDITION",
    "ABORTED", "OUT_OF_RANGE", "UNIMPLEMENTED", "INTERNAL", "UNAVAILABLE", "DATA_LOSS",
    "UNAUTHENTICATED",
})
_STREAM_VALIDATION_REASONS = {
    (ValueError, "stream image format or geometry changed"): "geometry_changed",
    (ValueError, "RGB888 frame has an invalid complete-payload length"): "payload_length_invalid",
    (ValueError, "source rotation changed or differs from calibration"): "rotation_changed",
    (ValueError, "source sequence and timestamp must increase"): "source_order_invalid",
    (ValueError, "clock sample has excessive uncertainty"): "clock_sample_uncertain",
    (ValueError, "receipt predates clock anchor"): "receipt_before_anchor",
    (ValueError, "host wall clock changed; restart stream and history"): "clock_offset_changed",
    (ValueError, "source timestamp is outside the compatible monotonic clock range"):
        "source_timestamp_out_of_range",
    (ValueError, "source timestamp must be an integer >= 1"): "source_timestamp_invalid",
    (RuntimeError, "shared frame lock unavailable"): "shared_frame_lock_timeout",
}
_CLOCK_DIAGNOSTIC_FIELDS = frozenset({
    "anchor_span_seconds", "receipt_span_seconds", "offset_low_change_seconds",
    "offset_high_change_seconds", "anchor_age_seconds",
})
_CLOCK_FAILURE_REASONS = frozenset({
    "clock_sample_uncertain", "receipt_before_anchor", "clock_offset_changed",
    "source_timestamp_out_of_range",
})
_STREAM_FAILURE_BYTES = 1024


def _sanitize_clock_diagnostics(raw: Any) -> dict | None:
    if not isinstance(raw, dict):
        return None
    result = {}
    for name in sorted(_CLOCK_DIAGNOSTIC_FIELDS):
        value = raw.get(name)
        if type(value) not in (int, float):
            return None
        try:
            if not math.isfinite(value):
                return None
        except OverflowError:
            return None
        if name.endswith("span_seconds") and value < 0:
            return None
        result[name] = float(value)
    return result


def sanitize_stream_failure(raw: Any) -> dict | None:
    """Only fixed diagnostic enums cross process/CLI boundaries; never error text."""
    if not isinstance(raw, dict):
        return None
    stage, reason = raw.get("stage"), raw.get("reason")
    if not isinstance(stage, str) or stage not in STREAM_FAILURE_STAGES:
        return None
    result = {"stage": stage, "reason": reason if isinstance(reason, str)
              and reason in STREAM_FAILURE_REASONS else "unknown_exception"}
    status = raw.get("grpc_status")
    if reason == "grpc_error" and isinstance(status, str) and status in STREAM_GRPC_STATUSES:
        result["grpc_status"] = status
    if result["reason"] in _CLOCK_FAILURE_REASONS:
        clock = _sanitize_clock_diagnostics(raw.get("clock"))
        if clock is not None:
            result["clock"] = clock
    return result


def _stream_failure_details(stage: str, error: BaseException) -> dict:
    reason = "unknown_exception"
    # Match exact built-in type and a single literal argument. Calling str(error)
    # or serializing arbitrary args could expose RPC metadata or credentials.
    if type(error) in (ValueError, RuntimeError, ClockMappingError) and len(error.args) == 1 and type(error.args[0]) is str:
        category = ValueError if type(error) is ClockMappingError else type(error)
        reason = _STREAM_VALIDATION_REASONS.get((category, error.args[0]), reason)
    details = {"stage": stage, "reason": reason}
    if type(error) is ClockMappingError and reason in _CLOCK_FAILURE_REASONS:
        details["clock"] = error.clock_diagnostics
    try:
        import grpc
        if isinstance(error, grpc.RpcError):
            details["reason"] = "grpc_error"
            status = error.code()
            for candidate in grpc.StatusCode:
                if status is candidate:
                    details["grpc_status"] = candidate.name
                    break
    except BaseException:
        pass  # Diagnostic collection cannot replace the original failure.
    return sanitize_stream_failure(details) or {"stage": "receive", "reason": "unknown_exception"}


def _safe_failure_code(value: str | None) -> str | None:
    if value is None or value == "":
        return None
    return value if value in TRANSPORT_FAILURE_CODES else "unknown_transport_failure"


@dataclass(frozen=True)
class EmulatorStreamConfig:
    endpoint: str
    row_order: str
    source_uncertainty_seconds: float
    max_offset_change_seconds: float = 0.002
    width: int = 1200
    height: int = 540
    display_width: int = 2400
    display_height: int = 1080
    accelerate: tuple[int, int] = (2140, 880)
    brake_reverse: tuple[int, int] = (388, 880)
    display: int = 0
    expected_rotation: int | None = None
    rotate_quarter_turns: int = 0
    touch_rotation_quarter_turns: int = 0
    max_action_age_seconds: float = 0.1
    rpc_timeout_seconds: float = 0.02
    command_timeout_seconds: float = 1.0
    startup_timeout_seconds: float = 10.0
    guardian_timeout_seconds: float = 0.05
    diagnostic_trace: bool = False
    transport_channel: str = "auto"
    input_mode: str = "atomic_unary"
    tls_root_certificates: bytes | None = field(default=None, repr=False)
    authorization: str | None = field(default=None, repr=False)

    def __post_init__(self):
        if type(self.diagnostic_trace) is not bool:
            raise ValueError("diagnostic_trace must be a boolean")
        if self.transport_channel not in {"auto", "mmap", "grpc"}:
            raise ValueError("transport_channel must be auto, mmap, or grpc")
        if self.input_mode not in {"atomic_unary", "stream"}:
            raise ValueError("input_mode must be atomic_unary or stream")
        match = re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\]):([0-9]+)", self.endpoint)
        if not match or not 1 <= int(match.group(1)) <= 65535:
            raise ValueError("endpoint must explicitly name a loopback host and TCP port")
        if self.row_order not in {"top_down", "bottom_up"}:
            raise ValueError("row_order must explicitly be top_down or bottom_up")
        for name in ("rotate_quarter_turns", "touch_rotation_quarter_turns"):
            if type(getattr(self, name)) is not int or not 0 <= getattr(self, name) <= 3:
                raise ValueError(f"{name} must be an integer in [0, 3]")
        for name in ("width", "height", "display_width", "display_height"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.width * self.height > 16_777_216:
            raise ValueError("stream exceeds 16 megapixels")
        if type(self.display) is not int or self.display < 0:
            raise ValueError("display must be a nonnegative integer")
        if self.expected_rotation is not None and (type(self.expected_rotation) is not int
                                                    or not 0 <= self.expected_rotation <= 3):
            raise ValueError("expected_rotation must be an emulator rotation enum in [0, 3]")
        for name in ("accelerate", "brake_reverse"):
            point = getattr(self, name)
            if (not isinstance(point, (tuple, list)) or len(point) != 2
                    or any(type(v) is not int for v in point)
                    or not 0 <= point[0] < self.display_width
                    or not 0 <= point[1] < self.display_height):
                raise ValueError(f"{name} must be inside the original display")
            object.__setattr__(self, name, tuple(point))
        if self.accelerate == self.brake_reverse:
            raise ValueError("pedal coordinates must be distinct")
        for name in ("source_uncertainty_seconds", "max_offset_change_seconds", "max_action_age_seconds",
                     "rpc_timeout_seconds", "command_timeout_seconds",
                     "startup_timeout_seconds", "guardian_timeout_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if value < 0 or (value == 0 and name not in ("source_uncertainty_seconds", "max_offset_change_seconds")):
                raise ValueError(f"{name} is out of range")
        if self.max_action_age_seconds > 0.25:
            raise ValueError("action freshness must not exceed 250 ms")
        if self.rpc_timeout_seconds >= self.max_action_age_seconds:
            raise ValueError("RPC timeout must be shorter than the action freshness bound")
        if self.guardian_timeout_seconds <= self.rpc_timeout_seconds:
            raise ValueError("guardian timeout must exceed one bounded touch RPC")
        if self.guardian_timeout_seconds + self.rpc_timeout_seconds + 0.005 > self.max_action_age_seconds:
            raise ValueError("guardian detection plus release RPC budget exceeds action freshness")
        if self.authorization is not None and (
            not isinstance(self.authorization, str) or not self.authorization
            or any(ord(c) < 32 or ord(c) > 126 for c in self.authorization)
        ):
            raise ValueError("authorization must be printable ASCII metadata")
        if self.tls_root_certificates is not None and not isinstance(self.tls_root_certificates, bytes):
            raise ValueError("TLS root certificates must be bytes")


@dataclass(frozen=True)
class RawFrame:
    pixels: np.ndarray
    captured_at: float
    received_at: float
    sequence_id: int
    decoded_at: float | None = None
    shared_published_at: float | None = None
    shared_taken_at: float | None = None
    clock_offset_drift_seconds: float | None = None
    grpc_deserialize_started_at: float | None = None
    grpc_deserialize_completed_at: float | None = None
    grpc_deserialize_cpu_seconds: float | None = None
    grpc_next_started_at: float | None = None
    grpc_iterator_returned_at: float | None = None


@dataclass(frozen=True)
class _ReceivedImage:
    """Local callback/iterator boundaries, not a network receipt timestamp."""

    message: Any
    deserialize_started_at: float
    deserialize_completed_at: float
    deserialize_cpu_seconds: float
    next_started_at: float
    iterator_returned_at: float

    # Cleanup and clock probes inspect these source values after decoding.
    # Forward the original protobuf metadata without synthesizing timestamps
    # or exposing the envelope's local observations as source provenance.
    @property
    def seq(self) -> int:
        return self.message.seq

    @property
    def timestampUs(self) -> int:
        return self.message.timestampUs


def native_touch_point(config: EmulatorStreamConfig, x: int, y: int) -> tuple[int, int]:
    """Invert the explicitly calibrated natural-display-to-game rotation."""
    turns = config.touch_rotation_quarter_turns
    if turns == 1:
        return config.display_height - 1 - y, x
    if turns == 2:
        return config.display_width - 1 - x, config.display_height - 1 - y
    if turns == 3:
        return y, config.display_width - 1 - x
    return x, y


def expected_stream_geometry(config: EmulatorStreamConfig) -> tuple[int, int, int | None]:
    """Return source width, source height, and the calibrated source rotation."""
    if config.rotate_quarter_turns % 2:
        width, height = config.height, config.width
    else:
        width, height = config.width, config.height
    return width, height, config.expected_rotation


def validate_stream_image_format(config: EmulatorStreamConfig, image_format: Any) -> None:
    """Reject a stream whose source geometry is not the configured source."""
    from .emulator_proto import RGB888

    width, height, expected_rotation = expected_stream_geometry(config)
    if (image_format.format != RGB888 or image_format.width != width
            or image_format.height != height or image_format.display != config.display):
        raise ValueError("stream image format or geometry changed")
    rotation = int(image_format.rotation.rotation)
    if rotation not in range(4) or (expected_rotation is not None and rotation != expected_rotation):
        raise ValueError("source rotation changed or differs from calibration")


class FrameDecoder:
    """Validate real source metadata; convert bottom-up raw rows explicitly."""

    def __init__(self, config: EmulatorStreamConfig, *, anchor: ClockSample | None = None,
                 mmap_view: memoryview | None = None):
        self.config = config
        self._mmap_view = mmap_view
        self.mapper = SameHostClockMapper(
            anchor or ClockSample.now(),
            source_uncertainty_seconds=config.source_uncertainty_seconds,
            max_offset_change_seconds=config.max_offset_change_seconds,
        )
        self._last: tuple[int, int] | None = None
        self._rotation = config.expected_rotation

    def _validate_and_source_buf(self, message: Any, *, receipt: ClockSample | None = None):
        delivered = message if isinstance(message, _ReceivedImage) else None
        if delivered is not None:
            message = delivered.message
        cfg = self.config
        source_width, source_height, _ = expected_stream_geometry(cfg)
        validate_stream_image_format(cfg, message.format)
        rotation = int(message.format.rotation.rotation)
        if self._rotation is not None and rotation != self._rotation:
            raise ValueError("source rotation changed or differs from calibration")
        expected_bytes = cfg.width * cfg.height * 3
        raw_bytes = message.image
        if len(raw_bytes) == 0 and self._mmap_view is not None and cfg.transport_channel != "grpc":
            src_buf = self._mmap_view[:expected_bytes]
        elif len(raw_bytes) == expected_bytes:
            src_buf = raw_bytes
        else:
            raise ValueError("RGB888 frame has an invalid complete-payload length")
        seq, timestamp = int(message.seq), int(message.timestampUs)
        if self._last is not None and (seq <= self._last[0] or timestamp <= self._last[1]):
            raise ValueError("source sequence and timestamp must increase")
        sample = receipt or ClockSample.now()
        captured = self.mapper.map_timestamp(timestamp, receipt=sample)
        return delivered, src_buf, source_width, source_height, seq, timestamp, rotation, sample, captured

    def decode(self, message: Any, *, receipt: ClockSample | None = None) -> RawFrame:
        cfg = self.config
        delivered, src_buf, source_width, source_height, seq, timestamp, rotation, sample, captured = (
            self._validate_and_source_buf(message, receipt=receipt)
        )
        pixels = np.frombuffer(src_buf, dtype=np.uint8).reshape(source_height, source_width, 3)
        if cfg.row_order == "bottom_up":
            pixels = pixels[::-1]
        if cfg.rotate_quarter_turns:
            pixels = np.rot90(pixels, cfg.rotate_quarter_turns)
            # NumPy's generic three-byte strided pixel copy is substantially
            # slower than its byte-channel loops for the calibrated rotation.
            # Every channel still copies the same view into owned C-order RGB.
            owned = np.empty(pixels.shape, dtype=np.uint8)
            for channel in range(3):
                owned[:, :, channel] = pixels[:, :, channel]
            pixels = owned
        else:
            pixels = pixels.copy(order="C")
        pixels.flags.writeable = False
        self._last = seq, timestamp
        self._rotation = rotation
        return RawFrame(pixels, captured, sample.monotonic_after, seq,
                        decoded_at=time.monotonic(),
                        clock_offset_drift_seconds=self.mapper.offset_drift_seconds(sample),
                        grpc_deserialize_started_at=delivered.deserialize_started_at if delivered else None,
                        grpc_deserialize_completed_at=delivered.deserialize_completed_at if delivered else None,
                        grpc_deserialize_cpu_seconds=delivered.deserialize_cpu_seconds if delivered else None,
                        grpc_next_started_at=delivered.next_started_at if delivered else None,
                        grpc_iterator_returned_at=delivered.iterator_returned_at if delivered else None)

    def decode_into_slot(self, message: Any, dst_slot_buf: Any, *, receipt: ClockSample | None = None) -> RawFrame:
        """Zero-extra-copy decode straight from MMAP/gRPC into a _SharedFrame slot."""
        cfg = self.config
        delivered, src_buf, source_width, source_height, seq, timestamp, rotation, sample, captured = (
            self._validate_and_source_buf(message, receipt=receipt)
        )
        src_view = np.frombuffer(src_buf, dtype=np.uint8).reshape(source_height, source_width, 3)
        dst_view = np.frombuffer(dst_slot_buf, dtype=np.uint8).reshape(cfg.height, cfg.width, 3)
        if cfg.row_order == "bottom_up":
            src_view = src_view[::-1]
        if cfg.rotate_quarter_turns:
            rotated = np.rot90(src_view, cfg.rotate_quarter_turns)
            for channel in range(3):
                dst_view[:, :, channel] = rotated[:, :, channel]
        else:
            np.copyto(dst_view, src_view)
        self._last = seq, timestamp
        self._rotation = rotation
        # Return metadata-only RawFrame (pixels is empty view; _SharedFrame.publish_slot uses dst_slot_buf)
        return RawFrame(dst_view, captured, sample.monotonic_after, seq,
                        decoded_at=time.monotonic(),
                        clock_offset_drift_seconds=self.mapper.offset_drift_seconds(sample),
                        grpc_deserialize_started_at=delivered.deserialize_started_at if delivered else None,
                        grpc_deserialize_completed_at=delivered.deserialize_completed_at if delivered else None,
                        grpc_deserialize_cpu_seconds=delivered.deserialize_cpu_seconds if delivered else None,
                        grpc_next_started_at=delivered.next_started_at if delivered else None,
                        grpc_iterator_returned_at=delivered.iterator_returned_at if delivered else None)


class _GrpcClient:
    def __init__(self, config: EmulatorStreamConfig):
        try:
            import grpc
            from google.protobuf.empty_pb2 import Empty
            from .emulator_proto import Image, ImageFormat, InputEvent, SERVICE, TouchEvent
        except ImportError as exc:
            raise RuntimeError("continuous transport requires the streaming extra (grpcio, protobuf)") from exc
        self.config = config
        self._capture_trace = None
        self._mmap_fd: int | None = None
        self._mmap_path: str | None = None
        self._mmap_obj: mmap.mmap | None = None
        self._mmap_view: memoryview | None = None
        self._input_stream_queue: queue.Queue | None = None
        self._input_stream_future = None
        options = [("grpc.max_receive_message_length", config.width * config.height * 3 + 65536),
                   ("SingleThreadedUnaryStream", 1)]
        if config.tls_root_certificates is None:
            self.channel = grpc.insecure_channel(config.endpoint, options=options)
        else:
            self.channel = grpc.secure_channel(
                config.endpoint, grpc.ssl_channel_credentials(config.tls_root_certificates), options=options)
        self.metadata = (() if config.authorization is None
                         else (("authorization", config.authorization),))

        def deserialize_image(payload):
            started = time.monotonic()
            cpu_started = time.thread_time_ns()
            trace = self._capture_trace
            if trace is not None:
                trace.record("deserialize_enter", at=started)
            message = Image.FromString(payload)
            cpu = (time.thread_time_ns() - cpu_started) / 1_000_000_000
            completed = time.monotonic()
            if trace is not None:
                trace.record("deserialize_end", message=message, at=completed)
            return message, started, completed, cpu

        self._stream = self.channel.unary_stream(
            SERVICE + "streamScreenshot", request_serializer=ImageFormat.SerializeToString,
            response_deserializer=deserialize_image)
        self._touch = self.channel.unary_unary(
            SERVICE + "sendTouch", request_serializer=TouchEvent.SerializeToString,
            response_deserializer=Empty.FromString)
        self._raw_touch = self.channel.unary_unary(
            SERVICE + "sendTouch",
            request_serializer=lambda payload: payload,
            response_deserializer=lambda payload: payload,
        )
        self._stream_input = self.channel.stream_unary(
            SERVICE + "streamInputEvent",
            request_serializer=lambda payload: payload,
            response_deserializer=lambda payload: payload,
        )
        # Pre-serialize the 3 atomic multi-touch payloads once at startup so hot-path
        # action switching sends ONE 18-byte packet with zero protobuf allocation.
        self._raw_release_all = self._serialize_contacts(
            [(0, *config.accelerate, 0), (1, *config.brake_reverse, 0), (2, 0, 0, 0)]
        )
        self._raw_accel_atomic = self._serialize_contacts(
            [(1, *config.brake_reverse, 0), (0, *config.accelerate, 1)]
        )
        self._raw_brake_atomic = self._serialize_contacts(
            [(0, *config.accelerate, 0), (1, *config.brake_reverse, 1)]
        )
        self._raw_stream_release = self._wrap_input_event_bytes(self._raw_release_all)
        self._raw_stream_accel = self._wrap_input_event_bytes(self._raw_accel_atomic)
        self._raw_stream_brake = self._wrap_input_event_bytes(self._raw_brake_atomic)
        self.call = None
        try:
            grpc.channel_ready_future(self.channel).result(timeout=config.startup_timeout_seconds)
            if config.input_mode == "stream":
                self._start_input_stream()
        except BaseException:
            self.channel.close()
            raise

    def _serialize_contacts(self, contacts: list[tuple[int, int, int, int]]) -> bytes:
        from .emulator_proto import TouchEvent
        event = TouchEvent(display=self.config.display)
        for identifier, x, y, pressure in contacts:
            tx, ty = native_touch_point(self.config, x, y)
            event.touches.add(identifier=identifier, x=tx, y=ty, pressure=pressure)
        return event.SerializeToString()

    @staticmethod
    def _wrap_input_event_bytes(touch_bytes: bytes) -> bytes:
        from .emulator_proto import InputEvent, TouchEvent
        ie = InputEvent(touch_event=TouchEvent.FromString(touch_bytes))
        return ie.SerializeToString()

    def _start_input_stream(self) -> None:
        q: queue.Queue = queue.Queue()
        self._input_stream_queue = q
        def _gen():
            while True:
                item = q.get()
                if item is None:
                    return
                yield item
        self._input_stream_future = self._stream_input.future(_gen(), metadata=self.metadata)

    def _ensure_mmap(self) -> str:
        if self._mmap_path is not None:
            return self._mmap_path
        cfg = self.config
        size = cfg.width * cfg.height * 3 + 4096
        fd, path = tempfile.mkstemp(prefix="dawn_emu_mmap_", suffix=".raw")
        os.ftruncate(fd, size)
        mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self._mmap_fd = fd
        self._mmap_path = path
        self._mmap_obj = mm
        self._mmap_view = memoryview(mm)
        return path

    @property
    def mmap_view(self) -> memoryview | None:
        return self._mmap_view

    def frames(self):
        from .emulator_proto import ImageFormat, ImageTransport, RGB888, TRANSPORT_MMAP
        cfg = self.config
        width, height = ((cfg.height, cfg.width) if cfg.rotate_quarter_turns % 2 else (cfg.width, cfg.height))
        request = ImageFormat(format=RGB888, width=width, height=height, display=cfg.display)
        if cfg.transport_channel in {"auto", "mmap"}:
            mmap_path = self._ensure_mmap()
            request.transport.CopyFrom(ImageTransport(channel=TRANSPORT_MMAP, handle=f"file://{mmap_path}"))
        self.call = self._stream(request, metadata=self.metadata)
        iterator = iter(self.call)
        while True:
            next_started = time.monotonic()
            trace = self._capture_trace
            if trace is not None:
                trace.record("next_enter", at=next_started)
            try:
                message, started, completed, cpu = next(iterator)
            except StopIteration:
                return
            returned = time.monotonic()
            if trace is not None:
                trace.record("iterator_return", message=message, at=returned)
            yield _ReceivedImage(message, started, completed, cpu, next_started, returned)

    def touch(self, contacts: list[tuple[int, int, int, int]]):
        from .emulator_proto import TouchEvent
        event = TouchEvent(display=self.config.display)
        for identifier, x, y, pressure in contacts:
            x, y = native_touch_point(self.config, x, y)
            # Leave expiration at the emulator default, never NEVER_EXPIRE.
            event.touches.add(identifier=identifier, x=x, y=y, pressure=pressure)
        self._touch(event, timeout=self.config.rpc_timeout_seconds, metadata=self.metadata)

    def apply_atomic_action(self, action: HCRAction) -> None:
        """Send one pre-serialized atomic multi-touch packet (release old + press new)."""
        if self.config.input_mode == "stream" and self._input_stream_queue is not None:
            if action == HCRAction.ACCELERATE:
                self._input_stream_queue.put(self._raw_stream_accel)
            elif action == HCRAction.BRAKE_REVERSE:
                self._input_stream_queue.put(self._raw_stream_brake)
            else:
                self._input_stream_queue.put(self._raw_stream_release)
            return
        if action == HCRAction.ACCELERATE:
            payload = self._raw_accel_atomic
        elif action == HCRAction.BRAKE_REVERSE:
            payload = self._raw_brake_atomic
        else:
            payload = self._raw_release_all
        self._raw_touch(payload, timeout=self.config.rpc_timeout_seconds, metadata=self.metadata)

    def release_all(self):
        self._raw_touch(self._raw_release_all, timeout=self.config.rpc_timeout_seconds, metadata=self.metadata)

    def close(self):
        if self._input_stream_queue is not None:
            try:
                self._input_stream_queue.put(None)
                if self._input_stream_future is not None:
                    self._input_stream_future.cancel()
            except Exception:
                pass
            self._input_stream_queue = None
            self._input_stream_future = None
        if self.call is not None:
            self.call.cancel()
        self.channel.close()
        if self._mmap_view is not None:
            try:
                self._mmap_view.release()
            except Exception:
                pass
            self._mmap_view = None
        if self._mmap_obj is not None:
            try:
                self._mmap_obj.close()
            except Exception:
                pass
            self._mmap_obj = None
        if self._mmap_fd is not None:
            try:
                os.close(self._mmap_fd)
            except Exception:
                pass
            self._mmap_fd = None
        if self._mmap_path is not None:
            try:
                os.unlink(self._mmap_path)
            except OSError:
                pass
            self._mmap_path = None


class HeldPedals:
    """Process-local held contact state; caller runs tick even if learner dies."""

    def __init__(self, client, config: EmulatorStreamConfig, *, clock=time.monotonic):
        self.client, self.config, self.clock = client, config, clock
        self.action = HCRAction.COAST
        self.expires_at = 0.0
        self._last_sent = 0.0
        self._last_sequence = -1
        self.lease_expirations = 0
        self.release()

    def release(self):
        # Unconditional: a lost acknowledgement can hide a successfully pressed pedal.
        self.client.release_all()
        self.action, self.expires_at = HCRAction.COAST, 0.0

    def tick(self):
        if self.action != HCRAction.COAST and self.clock() >= self.expires_at:
            self.lease_expirations += 1
            self.release()

    def apply(self, action: HCRAction, *, expires_at: float, source_sequence_id: int,
              source_captured_at: float) -> dict:
        now = self.clock()
        if not isinstance(action, HCRAction):
            raise ValueError("action must be HCRAction")
        if (type(source_sequence_id) is not int or source_sequence_id <= self._last_sequence
                or not math.isfinite(expires_at) or not math.isfinite(source_captured_at)
                or source_captured_at > now or expires_at <= now
                or expires_at > source_captured_at + self.config.max_action_age_seconds + 1e-9):
            self.release()
            return {"accepted": False, "applied_action": 0, "accepted_at": self.clock(),
                    "acknowledgement": "scheduling", "reason": "stale_or_invalid_source",
                    "lease_expirations": self.lease_expirations}
        self._last_sequence = source_sequence_id
        self.tick()
        try:
            if action != self.action:
                atomic = getattr(self.client, "apply_atomic_action", None)
                if callable(atomic):
                    # Single atomic multi-touch packet releases the prior pedal and
                    # presses the new pedal in one round-trip (2.6x faster switch).
                    self.action = action
                    atomic(action)
                    if action != HCRAction.COAST:
                        self._last_sent = self.clock()
                else:
                    self.release()
                    if action != HCRAction.COAST:
                        identifier, point = ((0, self.config.accelerate) if action == HCRAction.ACCELERATE
                                             else (1, self.config.brake_reverse))
                        # Record intent before dispatch to clean up after lost acknowledgements.
                        self.action = action
                        self.client.touch([(identifier, *point, 1)])
                        self._last_sent = self.clock()
            elif action != HCRAction.COAST and now - self._last_sent >= 60:
                # Refresh the same tracking ID before the emulator's 120-second expiry.
                atomic = getattr(self.client, "apply_atomic_action", None)
                if callable(atomic):
                    atomic(action)
                else:
                    identifier, point = ((0, self.config.accelerate) if action == HCRAction.ACCELERATE
                                         else (1, self.config.brake_reverse))
                    self.client.touch([(identifier, *point, 1)])
                self._last_sent = self.clock()
            if self.clock() >= expires_at:
                self.release()
                return {"accepted": False, "applied_action": 0, "accepted_at": self.clock(),
                        "acknowledgement": "scheduling", "reason": "expired_during_dispatch",
                        "lease_expirations": self.lease_expirations}
            self.expires_at = expires_at if action != HCRAction.COAST else 0.0
            return {"accepted": True, "applied_action": int(action), "accepted_at": self.clock(),
                    "acknowledgement": "scheduling", "lease_expirations": self.lease_expirations}
        except BaseException:
            self.release()
            raise

    def tap(self, x: int, y: int):
        if (type(x) is not int or type(y) is not int or not 0 <= x < self.config.display_width
                or not 0 <= y < self.config.display_height):
            raise ValueError("menu tap must be inside original display coordinates")
        self.release()
        try:
            self.client.touch([(2, x, y, 1)])
            # A menu tap, never used for driving. Its release is a distinct event.
            self.client.touch([(2, x, y, 0)])
        finally:
            self.release()


_CAPTURE_TRACE_STAGES = (
    "next_enter", "deserialize_enter", "deserialize_end", "iterator_return",
    "decode_enter", "decode_end", "publish_enter", "publish_end", "receive_stopped",
)
_CAPTURE_TRACE_CODES = {stage: index for index, stage in enumerate(_CAPTURE_TRACE_STAGES, 1)}


class _CaptureTrace:
    """Opt-in numeric evidence; never wait for a diagnostic writer or reader.

    Storage is separate from pixel/provenance locks and survives worker exit.
    A busy diagnostic lock drops the event instead of delaying native work.
    Dropped-event accounting is a lower bound if its own advisory lock is busy.
    Snapshot only after halt/close: ordinary failure diagnostics use summary().
    """

    _WIDTH = 9

    def __init__(self, ctx, capacity=65536):
        # Eight events/frame at 60 Hz: retain about 136 seconds, covering a
        # whole 60-second native epoch plus startup and cleanup boundaries.
        if type(capacity) is not int or not 1 <= capacity <= 65536:
            raise ValueError("capture trace capacity must be in 1..65536")
        self.capacity = capacity
        self.lock = ctx.Lock()
        self.rows = ctx.RawArray("d", capacity * self._WIDTH)
        self.recorded = ctx.RawValue("Q", 0)
        self.drop_lock = ctx.Lock()
        self.dropped = ctx.RawValue("Q", 0)
        self.drop_count_inexact = ctx.RawValue("b", 0)

    def _drop(self):
        try:
            if not self.drop_lock.acquire(block=False):
                self.drop_count_inexact.value = 1
                return
            try:
                self.dropped.value += 1
            finally:
                self.drop_lock.release()
        except BaseException:
            # Diagnostic bookkeeping cannot replace a collection exception.
            self.drop_count_inexact.value = 1

    def record(self, stage, *, message=None, frame=None, at=None):
        acquired = False
        try:
            code = _CAPTURE_TRACE_CODES.get(stage)
            observed = time.monotonic() if at is None else at
            if code is None or type(observed) not in (int, float) or not math.isfinite(observed):
                self._drop()
                return
            # Metadata is absent before deserialization; never carry the last
            # decoded source ID forward to label an unreceived next message.
            seq, timestamp, captured = math.nan, math.nan, math.nan
            validated = 0
            if message is not None:
                source_seq, source_timestamp = message.seq, message.timestampUs
                if (type(source_seq) is not int or not 0 <= source_seq <= 2 ** 53
                        or type(source_timestamp) is not int or not 0 <= source_timestamp <= 2 ** 53):
                    self._drop()
                    return
                seq, timestamp = source_seq, source_timestamp
            if frame is not None:
                if (not isinstance(frame, RawFrame) or type(frame.sequence_id) is not int
                        or not 0 <= frame.sequence_id <= 2 ** 53
                        or not math.isfinite(frame.captured_at)):
                    self._drop()
                    return
                if message is not None and seq != frame.sequence_id:
                    self._drop()
                    return
                seq, captured, validated = frame.sequence_id, frame.captured_at, 1
            row = (observed, code, threading.get_native_id(), time.thread_time_ns() / 1e9,
                   seq, timestamp, captured, validated)
            acquired = self.lock.acquire(block=False)
            if not acquired:
                self._drop()
                return
            ordinal = self.recorded.value
            start = (ordinal % self.capacity) * self._WIDTH
            self.rows[start:start + self._WIDTH] = (ordinal, *row)
            self.recorded.value = ordinal + 1
        except BaseException:
            self._drop()
        finally:
            if acquired:
                self.lock.release()

    def summary(self):
        # These are advisory counters. Do not acquire the frame or control lock.
        count = int(self.recorded.value)
        return {"enabled": True, "capacity": self.capacity, "recorded_events": count,
                "retained_events": min(count, self.capacity),
                "overwritten_events": max(0, count - self.capacity),
                "dropped_events_lower_bound": int(self.dropped.value),
                "drop_count_exact": not bool(self.drop_count_inexact.value)}

    def snapshot(self):
        if not self.lock.acquire(block=False):
            return {**self.summary(), "available": False, "reason": "trace_lock_busy"}
        try:
            count = int(self.recorded.value)
            retained = min(count, self.capacity)
            rows = [tuple(self.rows[(ordinal % self.capacity) * self._WIDTH:
                                    (ordinal % self.capacity + 1) * self._WIDTH])
                    for ordinal in range(count - retained, count)]
            summary = self.summary()
        finally:
            self.lock.release()
        entries = []
        for ordinal, at, code, native_id, cpu, seq, timestamp, captured, validated in rows:
            entry = {"ordinal": int(ordinal), "stage": _CAPTURE_TRACE_STAGES[int(code) - 1],
                     "monotonic_at": at, "native_thread_id": int(native_id),
                     "calling_thread_cpu_seconds": cpu,
                     "source_metadata_validated": bool(validated)}
            if math.isfinite(seq):
                entry["source_sequence_id"] = int(seq)
            if math.isfinite(timestamp):
                entry["source_timestamp_us"] = int(timestamp)
            if math.isfinite(captured):
                entry["captured_at"] = captured
            entries.append(entry)
        return {**summary, "available": True, "schema_version": 1,
                "scope": "current_transport_epoch_native_receive_boundaries",
                "clock": "host_monotonic_seconds",
                "retained_first_monotonic_at": entries[0]["monotonic_at"] if entries else None,
                "retained_last_monotonic_at": entries[-1]["monotonic_at"] if entries else None,
                "cpu_scope": "cumulative_calling_thread_cpu; compare_only_same_native_thread_id",
                "callback_scope": "Python callback entry is not network arrival or producer completion",
                "entries": entries}


class _SharedFrame:
    _SLOT_COUNT = 3

    def __init__(self, ctx, width, height, *, diagnostic_trace=False):
        self.width, self.height = width, height
        frame_bytes = width * height * 3
        # Three-slot ring buffer: producer copies 1.94 MB pixels into its private
        # writing slot and consumer copies out of its pinned reading slot completely
        # outside self.lock. self.lock only guards nanosecond slot-index swaps,
        # eliminating shared_frame_lock_timeout stalls during GC or OS preemption.
        self._slots = tuple(ctx.RawArray("B", frame_bytes) for _ in range(self._SLOT_COUNT))
        self._slot_meta = tuple(ctx.RawArray("d", 14) for _ in range(self._SLOT_COUNT))
        # [latest_slot, reading_slot, writing_slot]
        self._slot_state = ctx.RawArray("i", [-1, -1, 0])
        self.data = self._slots[0]
        # Capture, receipt, sequence, count, first capture, sequence gaps,
        # decode completion, shared publication, absolute anchor drift.
        # Five optional gRPC callback/iterator measurements follow the original
        # metadata. They share the same coherence lock as pixels and provenance.
        self.meta = ctx.RawArray("d", 14)
        self.lock = ctx.Lock()
        self.ready = _FrameWakeup(ctx)
        # Independent, best-effort diagnostics never block frame/control work.
        self.progress_lock = ctx.Lock()
        self.progress = ctx.RawArray("d", 10)
        self.capture_trace = _CaptureTrace(ctx) if diagnostic_trace else None

    def mark_receive(self, stage, frame=None):
        if not self.progress_lock.acquire(block=False):
            return
        try:
            self.progress[0:2] = stage, time.monotonic()
            if frame is not None:
                self.progress[2:9] = (frame.sequence_id, frame.captured_at, frame.received_at,
                    frame.grpc_deserialize_started_at or math.nan,
                    frame.grpc_deserialize_completed_at or math.nan,
                    frame.grpc_iterator_returned_at or math.nan,
                    frame.decoded_at or math.nan)
                self.progress[9] = math.nan
            if stage == 1 and frame is not None:
                # Atomically identify the frame whose publication just finished,
                # even when an earlier advisory progress write was skipped.
                self.progress[9] = self.meta[7]
        finally:
            self.progress_lock.release()

    def receive_diagnostics(self):
        if not self.progress_lock.acquire(block=False):
            return None
        try:
            values = tuple(self.progress)
        finally:
            self.progress_lock.release()
        stages = {1: "receive", 2: "decode", 3: "publish", 4: "stopped"}
        if int(values[0]) not in stages:
            return None
        out = {"stage": stages[int(values[0])], "entered_at": values[1],
               "observed_at": time.monotonic()}
        # These describe the last decoded frame, not a still-unreceived frame.
        if values[2] > 0:
            out.update({key: value for key, value in zip(("source_sequence_id", "captured_at", "received_at",
                "grpc_deserialize_started_at", "grpc_deserialize_completed_at", "grpc_iterator_returned_at",
                "decoded_at", "shared_published_at"), values[2:]) if math.isfinite(value)})
            out["source_sequence_id"] = int(values[2])
        return out

    def write_slot_buffer(self):
        """Return the producer's private writing slot buffer for zero-extra-copy decode."""
        slot = int(self._slot_state[2])
        return slot, self._slots[slot]

    def publish_written_slot(self, slot: int, frame: RawFrame):
        """Publish metadata and swap slot index after decode_into_slot populated _slots[slot]."""
        slot_meta = self._slot_meta[slot]
        slot_meta[0:3] = frame.captured_at, frame.received_at, frame.sequence_id
        slot_meta[6] = frame.decoded_at if frame.decoded_at is not None else math.nan
        slot_meta[8] = (frame.clock_offset_drift_seconds
                        if frame.clock_offset_drift_seconds is not None else math.nan)
        for index, name in enumerate(("grpc_deserialize_started_at", "grpc_deserialize_completed_at",
                                      "grpc_deserialize_cpu_seconds", "grpc_next_started_at",
                                      "grpc_iterator_returned_at"), 9):
            value = getattr(frame, name)
            slot_meta[index] = value if value is not None else math.nan
        if not self.lock.acquire(timeout=0.05):
            raise RuntimeError("shared frame lock unavailable")
        try:
            if self.meta[3] == 0:
                self.meta[4] = frame.captured_at
            else:
                self.meta[5] += max(0, frame.sequence_id - int(self.meta[2]) - 1)
            self.meta[0:3] = frame.captured_at, frame.received_at, frame.sequence_id
            self.meta[3] += 1
            published_at = time.monotonic()
            slot_meta[7] = published_at
            self.meta[7] = published_at
            self._slot_state[0] = slot
            reading = int(self._slot_state[1])
            for candidate in range(self._SLOT_COUNT):
                if candidate != slot and candidate != reading:
                    self._slot_state[2] = candidate
                    break
            self.ready.set()
        finally:
            self.lock.release()

    def publish(self, frame: RawFrame):
        # Copy full RGB frame and per-frame metadata into the producer's private
        # writing slot before acquiring self.lock so memory bandwidth never blocks
        # the consumer or triggers lock timeouts.
        slot = int(self._slot_state[2])
        np.frombuffer(self._slots[slot], dtype=np.uint8)[:] = frame.pixels.reshape(-1)
        self.publish_written_slot(slot, frame)

    def take(self, previous_count: int) -> tuple[RawFrame, int] | None:
        if not self.lock.acquire(timeout=0.05):
            raise RuntimeError("shared frame owner stalled or exited")
        try:
            count = int(self.meta[3])
            if count == previous_count:
                self.ready.clear()
                return None
            slot = int(self._slot_state[0])
            self._slot_state[1] = slot
            self.ready.clear()
        finally:
            self.lock.release()
        try:
            pixels = np.frombuffer(self._slots[slot], dtype=np.uint8).reshape(
                self.height, self.width, 3).copy()
            pixels.flags.writeable = False
            meta = tuple(self._slot_meta[slot])
            frame = RawFrame(pixels, meta[0], meta[1], int(meta[2]),
                             decoded_at=meta[6] if math.isfinite(meta[6]) else None,
                             shared_published_at=meta[7], shared_taken_at=time.monotonic(),
                             clock_offset_drift_seconds=meta[8] if math.isfinite(meta[8]) else None,
                             **{name: meta[index] if math.isfinite(meta[index]) else None
                                for index, name in enumerate(("grpc_deserialize_started_at", "grpc_deserialize_completed_at",
                                                              "grpc_deserialize_cpu_seconds", "grpc_next_started_at",
                                                              "grpc_iterator_returned_at"), 9)})
            return frame, count
        finally:
            if self.lock.acquire(timeout=0.05):
                try:
                    self._slot_state[1] = -1
                finally:
                    self.lock.release()
            else:
                self._slot_state[1] = -1


class _Flag:
    """A crash-tolerant shared flag without a lock a killed worker can strand.

    Multiprocessing Event uses an internal condition lock. Killing a process in
    set()/wait() can permanently strand that lock, including its supervisor.
    These byte flags are advisory wakeups only; frame coherence has a separately
    timed lock and lifecycle checks. Polling is bounded to two milliseconds.
    """

    def __init__(self, ctx):
        self.value = ctx.RawValue(ctypes.c_byte, 0)

    def set(self):
        self.value.value = 1

    def clear(self):
        self.value.value = 0

    def is_set(self):
        return bool(self.value.value)

    def wait(self, timeout):
        deadline = time.monotonic() + timeout
        while not self.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.002, remaining))
        return True


class _FrameWakeup(_Flag):
    """Single-consumer advisory wakeup without a crash-strandable event lock.

    The byte flag and timed shared-frame lock remain authoritative. A
    nonblocking datagram only wakes the consumer promptly; coalesced or lost
    notifications cannot lose a complete frame. Timeout-based lifecycle checks
    still run if a producer exits between setting the flag and sending.
    """

    def __init__(self, ctx):
        super().__init__(ctx)
        self._reader, self._writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._reader.setblocking(False)
        self._writer.setblocking(False)

    def set(self):
        pending = self.is_set()
        super().set()
        if not pending:
            try:
                self._writer.send(b"\0")
            except BlockingIOError:
                pass  # A queued notification already makes the reader ready.

    def clear(self):
        super().clear()
        # Called under the frame lock, so publication cannot refill the queue.
        while True:
            try:
                self._reader.recv(4096)
            except BlockingIOError:
                break

    def wait(self, timeout):
        if not self.is_set():
            select.select([self._reader], [], [], timeout)
        return self.is_set()

    def close(self):
        self._reader.close()
        self._writer.close()


def _fail(errors, stop, category):
    if not errors.value:
        errors.value = category.encode("ascii")[:127]
    stop.set()


def _record_thread_qos(target):
    evidence = request_interactive_thread_qos()
    if target is not None:
        target.value = json.dumps(evidence, separators=(",", ":")).encode("ascii")


def _guardian(config, stop, errors, bridge_beat, guardian_beat, ready, qos_diagnostic=None):
    client = None
    try:
        client = _GrpcClient(config)
        _record_thread_qos(qos_diagnostic)
        guardian_beat.value = time.monotonic()
        ready.set()
        started = time.monotonic()
        while not stop.is_set():
            now = time.monotonic()
            guardian_beat.value = now
            beat = bridge_beat.value
            if ((beat and now - beat > config.guardian_timeout_seconds)
                    or (not beat and now - started > config.startup_timeout_seconds)):
                _fail(errors, stop, "bridge_heartbeat_lost")
                break
            stop.wait(0.005)
    except BaseException:
        _fail(errors, stop, "release_guard_failed")
    finally:
        if client is not None:
            # Repeated releases catch a touch RPC already in flight on the bridge channel.
            # They cannot guarantee ordering during a stalled/disconnected emulator.
            for _ in range(3):
                try:
                    client.release_all()
                except Exception:
                    _fail(errors, stop, "independent_release_unconfirmed")
                time.sleep(config.rpc_timeout_seconds)
            client.close()


_FAST_REASON_TO_CODE = {
    None: 0,
    "unknown_source_frame": 1,
    "stale_or_invalid_source": 2,
    "expired_during_dispatch": 3,
}
_FAST_CODE_TO_REASON = {v: k for k, v in _FAST_REASON_TO_CODE.items()}


class _FastCommandChannel:
    """Zero-pickle shared-memory + AF_UNIX 1-byte wakeup IPC for hot-path apply/release.

    Replaces pickled mp.Pipe dicts + 2 ms poll intervals with a fixed 64-byte shared
    memory request/reply block and immediate kernel wakeup (<10 us round-trip).
    """

    def __init__(self, ctx):
        # req_ints: [cmd_id, op (1=apply, 2=release), action, source_seq]
        # req_doubles: [expires_at]
        self._req_i = ctx.RawArray("q", 4)
        self._req_d = ctx.RawArray("d", 1)
        # rep_ints: [rep_id, ok, accepted, applied_action, lease_expirations, reason_code]
        # rep_doubles: [accepted_at]
        self._rep_i = ctx.RawArray("q", 6)
        self._rep_d = ctx.RawArray("d", 1)
        self._bridge_req_r, self._host_req_w = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._host_rep_r, self._bridge_rep_w = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        for sock in (self._bridge_req_r, self._host_req_w, self._host_rep_r, self._bridge_rep_w):
            sock.setblocking(False)

    def send_and_wait(self, cmd_id: int, op: int, action: int, source_seq: int,
                      expires_at: float, timeout: float) -> dict:
        self._req_i[0] = cmd_id
        self._req_i[1] = op
        self._req_i[2] = action
        self._req_i[3] = source_seq
        self._req_d[0] = expires_at
        try:
            self._host_req_w.send(b"\x01")
        except BlockingIOError:
            pass
        r, _, _ = select.select([self._host_rep_r], [], [], timeout)
        if not r:
            raise RuntimeError("bridge acknowledgement timed out")
        while True:
            try:
                self._host_rep_r.recv(64)
            except BlockingIOError:
                break
        if int(self._rep_i[0]) != cmd_id or int(self._rep_i[1]) != 1:
            raise RuntimeError("bridge acknowledgement mismatch")
        result = {
            "accepted": bool(self._rep_i[2]),
            "applied_action": int(self._rep_i[3]),
            "accepted_at": float(self._rep_d[0]),
            "acknowledgement": "scheduling",
            "lease_expirations": int(self._rep_i[4]),
        }
        reason = _FAST_CODE_TO_REASON.get(int(self._rep_i[5]))
        if reason is not None:
            result["reason"] = reason
        return result

    @property
    def bridge_fd(self) -> int:
        return self._bridge_req_r.fileno()

    def bridge_recv(self) -> tuple[int, int, int, int, float]:
        while True:
            try:
                self._bridge_req_r.recv(64)
            except BlockingIOError:
                break
        return (
            int(self._req_i[0]),
            int(self._req_i[1]),
            int(self._req_i[2]),
            int(self._req_i[3]),
            float(self._req_d[0]),
        )

    def bridge_reply(self, cmd_id: int, result: dict) -> None:
        self._rep_i[0] = cmd_id
        self._rep_i[1] = 1
        self._rep_i[2] = 1 if result.get("accepted") else 0
        self._rep_i[3] = int(result.get("applied_action", 0))
        self._rep_i[4] = int(result.get("lease_expirations", 0))
        self._rep_i[5] = _FAST_REASON_TO_CODE.get(result.get("reason"), 0)
        self._rep_d[0] = float(result.get("accepted_at", time.monotonic()))
        try:
            self._bridge_rep_w.send(b"\x01")
        except BlockingIOError:
            pass

    def close(self) -> None:
        for sock in (self._bridge_req_r, self._host_req_w, self._host_rep_r, self._bridge_rep_w):
            try:
                sock.close()
            except Exception:
                pass


def _bridge(config, command, shared, stop, errors, bridge_beat, guardian_beat, guardian_ready,
            stream_failure, qos_diagnostics=None, fast_cmd=None):
    client = pedals = None
    stream_thread = None
    try:
        client = _GrpcClient(config)
        client._capture_trace = shared.capture_trace
        if not guardian_ready.wait(config.startup_timeout_seconds):
            raise RuntimeError("release guard did not become ready")
        if stop.is_set():
            raise RuntimeError("release guard failed during startup")
        pedals = HeldPedals(client, config)
        _record_thread_qos(qos_diagnostics.get("bridge_command") if qos_diagnostics is not None else None)
        recent = deque()
        recent_map: dict[int, float] = {}
        recent_lock = threading.Lock()

        def receive():
            stage = "decode"
            try:
                _record_thread_qos(qos_diagnostics.get("bridge_receive") if qos_diagnostics is not None else None)
                decoder = FrameDecoder(config)
                stage = "receive"
                shared.mark_receive(1)
                for message in client.frames():
                    if stop.is_set():
                        break
                    if decoder._mmap_view is None and client.mmap_view is not None:
                        decoder._mmap_view = client.mmap_view
                    stage = "decode"
                    shared.mark_receive(2)
                    trace = shared.capture_trace
                    if trace is not None:
                        trace.record("decode_enter", message=message)
                    slot, slot_buf = shared.write_slot_buffer()
                    frame = decoder.decode_into_slot(message, slot_buf)
                    if trace is not None:
                        trace.record("decode_end", message=message, frame=frame, at=frame.decoded_at)
                    with recent_lock:
                        recent.append(frame.sequence_id)
                        recent_map[frame.sequence_id] = frame.captured_at
                        while len(recent) > 256:
                            evicted = recent.popleft()
                            recent_map.pop(evicted, None)
                    stage = "publish"
                    shared.mark_receive(3, frame)
                    if trace is not None:
                        trace.record("publish_enter", message=message, frame=frame)
                    shared.publish_written_slot(slot, frame)
                    if trace is not None:
                        trace.record("publish_end", message=message, frame=frame)
                    stage = "receive"
                    shared.mark_receive(1, frame)
                if not stop.is_set():
                    _fail(errors, stop, "frame_stream_ended")
            except BaseException as exc:
                if not stop.is_set():
                    # One writer, one bounded write, before the stop flag. Later
                    # close/cancellation cannot overwrite this first stream error.
                    stream_failure.value = json.dumps(_stream_failure_details(stage, exc)).encode("ascii")
                    _fail(errors, stop, "frame_stream_failed")
            finally:
                if shared.capture_trace is not None:
                    shared.capture_trace.record("receive_stopped")
                shared.mark_receive(4)
                shared.ready.set()

        stream_thread = threading.Thread(target=receive, name="emulator-rgb-stream", daemon=True)
        stream_thread.start()
        bridge_beat.value = time.monotonic()
        command.send({"ready": True})
        last_id = 0
        pipe_fd = command.fileno()
        watch_fds = [fast_cmd.bridge_fd, pipe_fd] if fast_cmd is not None else [pipe_fd]
        while not stop.is_set():
            now = time.monotonic()
            bridge_beat.value = now
            if now - guardian_beat.value > config.guardian_timeout_seconds:
                _fail(errors, stop, "release_guard_heartbeat_lost")
                break
            pedals.tick()
            ready_fds, _, _ = select.select(watch_fds, [], [], 0.002)
            if not ready_fds:
                continue
            if fast_cmd is not None and fast_cmd.bridge_fd in ready_fds:
                cmd_id, op, act, seq, exp_at = fast_cmd.bridge_recv()
                if cmd_id <= last_id:
                    raise ValueError("invalid or out-of-order bridge command")
                last_id = cmd_id
                if op == 1:
                    with recent_lock:
                        captured_at = recent_map.get(seq)
                    if captured_at is None:
                        pedals.release()
                        result = {"accepted": False, "applied_action": 0,
                                  "accepted_at": time.monotonic(), "reason": "unknown_source_frame",
                                  "acknowledgement": "scheduling", "lease_expirations": pedals.lease_expirations}
                    else:
                        result = pedals.apply(HCRAction(act), expires_at=exp_at,
                                              source_sequence_id=seq, source_captured_at=captured_at)
                elif op == 2:
                    pedals.release()
                    result = {"accepted": True, "applied_action": 0, "accepted_at": time.monotonic(),
                              "acknowledgement": "scheduling", "lease_expirations": pedals.lease_expirations}
                else:
                    raise ValueError("unknown bridge operation")
                fast_cmd.bridge_reply(cmd_id, result)
            if pipe_fd not in ready_fds:
                continue
            try:
                request = command.recv()
            except EOFError:
                break  # Learner died: release in finally.
            if not isinstance(request, dict) or type(request.get("id")) is not int or request["id"] <= last_id:
                raise ValueError("invalid or out-of-order bridge command")
            last_id = request["id"]
            operation = request.get("operation")
            if operation == "close":
                pedals.release()
                command.send({"id": last_id, "ok": True})
                break
            if operation == "release":
                pedals.release()
                result = {"accepted": True, "applied_action": 0, "accepted_at": time.monotonic(),
                          "acknowledgement": "scheduling", "lease_expirations": pedals.lease_expirations}
            elif operation == "tap":
                pedals.tap(request["x"], request["y"])
                result = {"accepted": True, "accepted_at": time.monotonic(), "acknowledgement": "scheduling"}
            elif operation == "apply":
                seq = request["source_sequence_id"]
                with recent_lock:
                    captured_at = recent_map.get(seq)
                if captured_at is None:
                    pedals.release()
                    result = {"accepted": False, "applied_action": 0,
                              "accepted_at": time.monotonic(), "reason": "unknown_source_frame",
                              "acknowledgement": "scheduling", "lease_expirations": pedals.lease_expirations}
                else:
                    result = pedals.apply(HCRAction(request["action"]), expires_at=request["expires_at"],
                                          source_sequence_id=seq, source_captured_at=captured_at)
            else:
                raise ValueError("unknown bridge operation")
            command.send({"id": last_id, "ok": True, "result": result})
    except BaseException:
        _fail(errors, stop, "bridge_failed")
    finally:
        stop.set()
        shared.ready.set()
        if client is not None:
            try:
                client.release_all()
            except Exception:
                _fail(errors, stop, "bridge_release_unconfirmed")
            client.close()
        if stream_thread is not None:
            stream_thread.join(timeout=1)
        command.close()


class EmulatorStreamTransport:
    """Explicitly configured process-isolated transport. No screenshot polling.

    Construct only from a supported, session-owned integration. Unit and IPC
    integration tests use a loopback fake service; they establish no device FPS.
    Call close() on every exit path. A receipt acknowledges emulator scheduling,
    not Android execution. Separate live validation must prove useful timing.
    """

    def __init__(self, config: EmulatorStreamConfig):
        if not isinstance(config, EmulatorStreamConfig):
            raise TypeError("config must be EmulatorStreamConfig")
        self.config = config
        ctx = mp.get_context("spawn")
        self._shared = _SharedFrame(ctx, config.width, config.height,
                                    diagnostic_trace=config.diagnostic_trace)
        self._stop = _Flag(ctx)
        self._errors = ctx.RawArray(ctypes.c_char, 128)
        self._stream_failure = ctx.RawArray(ctypes.c_char, _STREAM_FAILURE_BYTES)
        self._thread_qos = {name: ctx.RawArray(ctypes.c_char, 1024)
                            for name in ("bridge_command", "bridge_receive", "guardian")}
        self._bridge_beat, self._guardian_beat = ctx.RawValue("d", 0), ctx.RawValue("d", 0)
        guardian_ready = _Flag(ctx)
        self._fast_cmd = _FastCommandChannel(ctx)
        self._command, child_command = ctx.Pipe(duplex=True)
        self._lock = threading.Lock()
        self._command_id, self._publication_count = 0, 0
        self._delivered_frames = 0
        self._closed = False
        self._close_requested = False
        self._error: str | None = None
        self._guardian = ctx.Process(
            target=_guardian, args=(config, self._stop, self._errors, self._bridge_beat,
                                    self._guardian_beat, guardian_ready, self._thread_qos["guardian"]),
            name="dawn-input-release-guard", daemon=True)
        self._bridge = ctx.Process(
            target=_bridge, args=(config, child_command, self._shared, self._stop, self._errors,
                                  self._bridge_beat, self._guardian_beat, guardian_ready,
                                  self._stream_failure, self._thread_qos, self._fast_cmd),
            name="dawn-emulator-stream", daemon=True)
        try:
            self._guardian.start()
            self._bridge.start()
            child_command.close()
            if not self._command.poll(config.startup_timeout_seconds + 2):
                raise RuntimeError("continuous bridge startup timed out")
            if self._command.recv() != {"ready": True}:
                raise RuntimeError("continuous bridge startup rejected")
            self._check()
        except BaseException:
            child_command.close()
            self.close()
            raise
        atexit.register(self.close)

    @property
    def safety_capabilities(self):
        return {"continuous_frame_stream": True, "persistent_held_contacts": True,
                "learner_independent_expiry": True, "independent_bridge_release_guard": True,
                "device_side_short_lease": False, "effective_input_timing_verified": False,
                "acknowledgement": "emulator_scheduling_only"}

    def _check(self):
        if self._closed:
            raise RuntimeError("continuous transport is closed")
        if self._errors.value:
            self._error = _safe_failure_code(self._errors.value.decode("ascii", errors="replace"))
        if self._error is not None or self._stop.is_set() or not self._bridge.is_alive() or not self._guardian.is_alive():
            raise RuntimeError("continuous transport failed: " + (_safe_failure_code(self._error) or "worker_stopped"))

    def diagnostics(self) -> dict:
        """Read safe lifecycle evidence even after failure/close; never make RPCs.

        Closed/stopped flags describe host lifecycle, not confirmed pedal
        release. Unknown internal text is reduced to a fixed failure code.
        """
        bridge_alive, guardian_alive = self._bridge.is_alive(), self._guardian.is_alive()
        stopped = self._stop.is_set()
        code = _safe_failure_code(self._errors.value.decode("ascii", errors="replace") or self._error)
        if code is None and not self._closed and (stopped or not bridge_alive or not guardian_alive):
            code = "worker_stopped"
        result = {"failure_code": code, "closed": self._closed, "stop_requested": stopped,
                  "close_requested": self._close_requested,
                  "bridge_alive": bridge_alive, "guardian_alive": guardian_alive,
                  "thread_qos": self._thread_qos_diagnostics(),
                  "receive_progress": self._shared.receive_diagnostics()}
        if self._shared.capture_trace is not None:
            result["capture_trace_summary"] = self._shared.capture_trace.summary()
        if code == "frame_stream_failed":
            try:
                detail = sanitize_stream_failure(json.loads(self._stream_failure.value))
            except (AttributeError, ValueError, TypeError):
                detail = None
            if detail is not None:
                result["stream_failure"] = detail
        return result

    def capture_trace_snapshot(self) -> dict | None:
        """Explicit post-halt/close trace export; no RPC, frame, or control lock.

        A trace is evidence only, never used to decide frame validity, leases,
        or recovery. Native receive callbacks and ordinary diagnostics do not
        construct this larger snapshot before controls have been released.
        """
        trace = self._shared.capture_trace
        return trace.snapshot() if trace is not None else None

    def _thread_qos_diagnostics(self) -> dict:
        result = {}
        for name, storage in self._thread_qos.items():
            try:
                value = json.loads(storage.value)
            except (ValueError, TypeError):
                continue  # A startup write may not yet have completed.
            if isinstance(value, dict):
                result[name] = {key: number for key, number in value.items()
                                if key in THREAD_QOS_FIELDS and type(number) is int}
        return result

    def read_latest(self, timeout_seconds: float) -> RawFrame | None:
        if isinstance(timeout_seconds, bool) or not math.isfinite(timeout_seconds) or timeout_seconds < 0:
            raise ValueError("frame timeout must be finite and nonnegative")
        deadline = time.monotonic() + timeout_seconds
        while True:
            self._check()
            value = self._shared.take(self._publication_count)
            if value is not None:
                frame, self._publication_count = value
                self._check()
                self._delivered_frames += 1
                return frame
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self._shared.ready.wait(min(remaining, 0.02))

    def _request(self, operation, **fields):
        with self._lock:
            self._check()
            self._command_id += 1
            try:
                self._command.send({"id": self._command_id, "operation": operation, **fields})
                if not self._command.poll(self.config.command_timeout_seconds):
                    raise RuntimeError("bridge acknowledgement timed out")
                reply = self._command.recv()
                if not reply.get("ok") or reply.get("id") != self._command_id:
                    raise RuntimeError("bridge acknowledgement mismatch")
                self._check()
                return reply.get("result")
            except BaseException:
                self._stop.set()
                raise

    def apply(self, action: HCRAction, *, expires_at: float, source_sequence_id: int) -> dict:
        if not isinstance(action, HCRAction):
            raise ValueError("action must be HCRAction")
        if (isinstance(expires_at, bool) or not isinstance(expires_at, (int, float))
                or not math.isfinite(expires_at) or type(source_sequence_id) is not int
                or source_sequence_id < 0):
            raise ValueError("action requires finite expiry and a nonnegative source sequence")
        with self._lock:
            self._check()
            self._command_id += 1
            try:
                result = self._fast_cmd.send_and_wait(
                    self._command_id, 1, int(action), source_sequence_id,
                    float(expires_at), self.config.command_timeout_seconds,
                )
                self._check()
                return result
            except BaseException:
                self._stop.set()
                raise

    def release(self):
        with self._lock:
            self._check()
            self._command_id += 1
            try:
                result = self._fast_cmd.send_and_wait(
                    self._command_id, 2, 0, 0, 0.0, self.config.command_timeout_seconds,
                )
                self._check()
                return result
            except BaseException:
                self._stop.set()
                raise

    def stats(self) -> dict:
        """Source messages and consumer deliveries, never invented display FPS."""
        qos = {name + "_" + key: value for name, evidence in self._thread_qos_diagnostics().items()
               for key, value in evidence.items()}
        if not self._shared.lock.acquire(timeout=0.05):
            raise RuntimeError("shared frame owner stalled or exited")
        try:
            count = int(self._shared.meta[3])
            span = self._shared.meta[0] - self._shared.meta[4] if count else 0.0
            return {
                **qos,
                "source_frames_received": count,
                "delivered_frames": self._delivered_frames,
                "source_sequence_gaps": int(self._shared.meta[5]),
                "source_span_seconds": span,
                "source_message_hz": (count - 1) / span if count > 1 and span > 0 else None,
                "latest_source_sequence_id": int(self._shared.meta[2]) if count else None,
                "consumer_overwritten_frames": max(
                    0, count - self._delivered_frames - int(count > self._publication_count)),
            }
        finally:
            self._shared.lock.release()

    def tap(self, x: int, y: int):
        return self._request("tap", x=x, y=y)

    def close(self):
        if self._closed:
            return
        self._close_requested = True
        self._stop.set()
        self._shared.ready.set()
        self._command.close()  # EOF also releases if the learner disappears.
        for process in (self._bridge, self._guardian):
            if process.pid is not None:
                process.join(timeout=2)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=1)
        if self._bridge.is_alive() or self._guardian.is_alive():
            # A stop request and even SIGTERM are not evidence of process
            # exit. Keep close retryable and expose the surviving workers.
            self._error = "worker_shutdown_unconfirmed"
            raise RuntimeError("continuous transport workers did not stop")
        self._shared.ready.close()
        self._fast_cmd.close()
        self._closed = True
        atexit.unregister(self.close)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


__all__ = [
    "EmulatorStreamConfig", "EmulatorStreamTransport", "FrameDecoder", "HeldPedals", "RawFrame",
    "expected_stream_geometry", "validate_stream_image_format",
]
