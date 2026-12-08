"""Continuous 60 Hz gRPC screenshot stream and non-blocking swipe dispatcher for Subway Surfers."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import queue
import threading
import time
from typing import Callable

import numpy as np

from .backend import SubwayBackendError, resolve_grpc_authorization
from .config import SubwayObservationConfig, SubwayTransportConfig, SubwayUIConfig
from .env import SubwayAction
from .vision import preprocess_observation


@dataclass(frozen=True)
class StreamFrame:
    rgb: np.ndarray            # HxWx3 uint8 (540x1200)
    obs_chw: np.ndarray        # CxHxW uint8 preprocessed frame (3x120x84)
    captured_at: float         # host monotonic timestamp
    sequence_id: int


class SubwayStreamClient:
    """Continuous 60 Hz gRPC receiver + 30 Hz 4-frame history + non-blocking swipe thread.

    Eliminates per-step RPC polling and swipe-blocking delays so the Subway Surfers
    control loop runs smoothly at 20 Hz (50 ms slots) on Apple Silicon.
    """

    def __init__(
        self,
        transport: SubwayTransportConfig,
        observation: SubwayObservationConfig,
        ui: SubwayUIConfig,
        *,
        swipe_steps: int = 2,
        swipe_duration_seconds: float = 0.012,
    ) -> None:
        import grpc
        from .. import emulator_proto as ep

        self.transport = transport
        self.observation = observation
        self.ui = ui
        self.swipe_steps = max(2, int(swipe_steps))
        self.swipe_duration_seconds = float(swipe_duration_seconds)
        self._ep = ep

        self._authorization = resolve_grpc_authorization(transport)
        self._metadata = (("authorization", self._authorization),)
        self._channel = grpc.insecure_channel(
            transport.endpoint,
            options=[
                ("grpc.max_receive_message_length", 32 * 1024 * 1024),
                ("grpc.keepalive_time_ms", 10_000),
            ],
        )
        self._stream_rpc = self._channel.unary_stream(
            ep.SERVICE + "streamScreenshot",
            request_serializer=ep.ImageFormat.SerializeToString,
            response_deserializer=ep.Image.FromString,
        )
        self._touch_rpc = self._channel.unary_unary(
            ep.SERVICE + "sendTouch",
            request_serializer=ep.TouchEvent.SerializeToString,
            response_deserializer=lambda payload: payload,
        )
        self._fmt = ep.ImageFormat(
            format=ep.RGB888,
            width=transport.capture_width,
            height=transport.capture_height,
        )

        self._lock = threading.Lock()
        self._frame_ready = threading.Event()
        self._stop = threading.Event()
        self._latest: StreamFrame | None = None
        # Store recent 30 Hz-spaced preprocessed frames for crisp 4-frame motion stacks (~100 ms span)
        self._history: deque[np.ndarray] = deque(maxlen=observation.frame_stack)
        self._last_history_time: float = 0.0
        self._history_period: float = 1.0 / 30.0

        self._seq: int = 0
        self._timestamps: deque[float] = deque(maxlen=120)
        self._stream_error: BaseException | None = None
        self._stream_call: object | None = None

        # Non-blocking gesture queue (max size 1: newest swipe replaces stale queued swipe)
        self._gesture_q: queue.Queue[tuple[str, tuple[int, ...]]] = queue.Queue(maxsize=2)
        self._recv_thread = threading.Thread(target=self._recv_loop, name="subway-grpc-recv", daemon=True)
        self._touch_thread = threading.Thread(target=self._touch_loop, name="subway-grpc-touch", daemon=True)
        self._started = False
        self._closed = False

    def start(self, *, timeout_seconds: float = 5.0) -> None:
        if self._started:
            return
        self._started = True
        self._recv_thread.start()
        self._touch_thread.start()
        if not self._frame_ready.wait(timeout=timeout_seconds):
            err = self._stream_error
            self.close()
            raise SubwayBackendError(f"Subway 60 Hz gRPC stream did not deliver a frame within {timeout_seconds}s: {err}")

    def _recv_loop(self) -> None:
        while not self._stop.is_set():
            try:
                call = self._stream_rpc(self._fmt, metadata=self._metadata)
                self._stream_call = call
                for img in call:
                    if self._stop.is_set():
                        break
                    now = time.monotonic()
                    w = int(img.format.width)
                    h = int(img.format.height)
                    expected = w * h * 3
                    if w <= 0 or h <= 0 or len(img.image) != expected:
                        continue
                    rgb = np.frombuffer(img.image, dtype=np.uint8).reshape((h, w, 3)).copy()
                    # Publish raw rgb immediately at 60 Hz; run resize only on the 30 Hz history cadence
                    # so latest_frame_age_ms drops by ~2.1 ms and CPU resize work is halved.
                    need_obs = (not self._history) or ((now - self._last_history_time) >= self._history_period * 0.85)
                    obs_chw = preprocess_observation(rgb, self.observation) if need_obs else self._history[-1]
                    with self._lock:
                        self._seq += 1
                        self._latest = StreamFrame(
                            rgb=rgb,
                            obs_chw=obs_chw,
                            captured_at=now,
                            sequence_id=self._seq,
                        )
                        self._timestamps.append(now)
                        if need_obs:
                            self._history.append(obs_chw)
                            self._last_history_time = now
                        self._frame_ready.set()
            except BaseException as exc:
                if self._stop.is_set():
                    break
                self._stream_error = exc
                time.sleep(0.15)

    def _send_swipe_blocking(self, x0: int, y0: int, x1: int, y1: int) -> None:
        ep = self._ep
        steps = self.swipe_steps
        dt = self.swipe_duration_seconds / float(steps)
        dw, dh = self.transport.display_width, self.transport.display_height
        for i in range(steps + 1):
            t = i / float(steps)
            jx = i % 2
            jy = (i + 1) % 2
            x = max(0, min(dw - 1, int(round(x0 + (x1 - x0) * t)) + jx))
            y = max(0, min(dh - 1, int(round(y0 + (y1 - y0) * t)) + jy))
            ev = ep.TouchEvent(display=self.transport.display)
            ev.touches.add(identifier=0, x=x, y=y, pressure=1 if i < steps else 0)
            self._touch_rpc(ev, metadata=self._metadata, timeout=self.transport.rpc_timeout_seconds)
            if i < steps:
                time.sleep(dt)

    def _send_tap_blocking(self, x: int, y: int, hold_seconds: float = 0.025) -> None:
        ep = self._ep
        ev1 = ep.TouchEvent(display=self.transport.display)
        ev1.touches.add(identifier=0, x=int(x), y=int(y), pressure=1)
        self._touch_rpc(ev1, metadata=self._metadata, timeout=self.transport.rpc_timeout_seconds)
        time.sleep(hold_seconds)
        ev0 = ep.TouchEvent(display=self.transport.display)
        ev0.touches.add(identifier=0, x=int(x), y=int(y), pressure=0)
        self._touch_rpc(ev0, metadata=self._metadata, timeout=self.transport.rpc_timeout_seconds)

    def _touch_loop(self) -> None:
        while not self._stop.is_set():
            try:
                kind, coords = self._gesture_q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if kind == "swipe":
                    self._send_swipe_blocking(*coords)
                elif kind == "tap":
                    self._send_tap_blocking(coords[0], coords[1])
                elif kind == "double_tap":
                    self._send_tap_blocking(coords[0], coords[1], hold_seconds=0.02)
                    time.sleep(0.055)
                    self._send_tap_blocking(coords[0], coords[1], hold_seconds=0.02)
            except BaseException as exc:
                self._stream_error = exc

    def latest(self) -> tuple[StreamFrame, np.ndarray]:
        """Return (newest StreamFrame, stacked CHW uint8 tensor of 4 recent 30 Hz frames)."""
        with self._lock:
            if self._latest is None:
                raise SubwayBackendError("No frame available from stream")
            frame = self._latest
            hist = list(self._history)
        while len(hist) < self.observation.frame_stack:
            hist.insert(0, frame.obs_chw)
        stack = np.concatenate(hist[-self.observation.frame_stack :], axis=0).astype(np.uint8, copy=False)
        return frame, stack

    def reset_history(self) -> None:
        with self._lock:
            self._history.clear()
            if self._latest is not None:
                for _ in range(self.observation.frame_stack):
                    self._history.append(self._latest.obs_chw)
                self._last_history_time = self._latest.captured_at

    def dispatch_action(self, action: int) -> None:
        """Queue a non-blocking fast_3pt swipe on the touch thread; NOOP drains stale queued swipes."""
        act = int(action)
        # Always drain any stale unexecuted gesture first (including on NOOP!)
        while True:
            try:
                self._gesture_q.get_nowait()
            except queue.Empty:
                break
        if act == SubwayAction.NOOP:
            return
        ui = self.ui
        if act == SubwayAction.LEFT:
            item = ("swipe", ui.swipe_left)
        elif act == SubwayAction.RIGHT:
            item = ("swipe", ui.swipe_right)
        elif act == SubwayAction.JUMP:
            item = ("swipe", ui.swipe_up)
        elif act == SubwayAction.ROLL:
            item = ("swipe", ui.swipe_down)
        elif act == SubwayAction.HOVERBOARD:
            item = ("double_tap", ui.hoverboard_tap)
        else:
            raise ValueError(f"Unsupported action: {act}")
        try:
            self._gesture_q.put_nowait(item)
        except queue.Full:
            pass

    def tap_sync(self, x: int, y: int) -> None:
        """Synchronous tap for menu/reset transitions (never used on hot gameplay ticks)."""
        self._send_tap_blocking(x, y)

    def diagnostics(self) -> dict[str, float | int]:
        with self._lock:
            ts = list(self._timestamps)
            seq = self._seq
            latest_t = self._latest.captured_at if self._latest is not None else 0.0
        hz = 0.0
        if len(ts) >= 2 and ts[-1] > ts[0]:
            hz = (len(ts) - 1) / (ts[-1] - ts[0])
        age_ms = max(0.0, (time.monotonic() - latest_t) * 1000.0) if latest_t > 0.0 else 0.0
        return {
            "frames_received": seq,
            "observed_source_hz": round(hz, 2),
            "latest_frame_age_ms": round(age_ms, 2),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._stream_call is not None:
            try:
                self._stream_call.cancel()  # type: ignore[attr-defined]
            except Exception:
                pass
        self._channel.close()
