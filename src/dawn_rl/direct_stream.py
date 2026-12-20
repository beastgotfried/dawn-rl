"""Direct zero-copy MMAP-to-Model streaming controller for 20 Hz HCR1 inference.

Streams raw RGB888 pixels written by the Android Emulator directly into a host
MMAP buffer straight into ``libdawn_fast`` (NEON HUD preprocessing + C 4-frame
history ring + Apple BNNS AMX/SME2 HudImpalaActorCritic forward) and dispatches
pre-serialized 18-byte atomic multi-touch packets over gRPC (unary or persistent
``streamInputEvent``) with zero intermediate copies, zero pickle IPC, and zero
PyTorch/ONNX runtime overhead on the hot path.
"""
from __future__ import annotations

import mmap
import os
import queue
import tempfile
import time
from typing import Any

import numpy as np

from .emulator_stream import (
    EmulatorStreamConfig,
    expected_stream_geometry,
    native_touch_point,
    validate_stream_image_format,
)
from .fast_inference import NativeBnnsPolicyRunner
from .hcr import HCRAction
from .hud_observations import FUEL_SHAPE, RPM_SHAPE, HudCalibration
from .hud_policy import HudImpalaActorCritic
from . import native_fast as _native_fast


def orient_source_frame(
    source: np.ndarray,
    config: EmulatorStreamConfig,
    destination: np.ndarray | None = None,
) -> np.ndarray:
    """Convert source bytes into the calibrated landscape model frame."""
    source_width, source_height, _ = expected_stream_geometry(config)
    expected_shape = (source_height, source_width, 3)
    if source.shape != expected_shape or source.dtype != np.uint8:
        raise ValueError("source frame shape or dtype does not match stream geometry")
    view = source[::-1] if config.row_order == "bottom_up" else source
    if config.rotate_quarter_turns:
        view = np.rot90(view, config.rotate_quarter_turns)
    if view.shape != (config.height, config.width, 3):
        raise ValueError("oriented frame shape does not match model geometry")
    if destination is None and view.flags.c_contiguous:
        return view
    if destination is None:
        destination = np.empty((config.height, config.width, 3), dtype=np.uint8)
    if destination.shape != (config.height, config.width, 3) or destination.dtype != np.uint8:
        raise ValueError("destination frame shape or dtype does not match model geometry")
    np.copyto(destination, view)
    return destination


class DirectEmulatorModelStream:
    """Zero-copy MMAP frame -> C NEON prep -> Apple BNNS model -> atomic input streamer."""

    def __init__(
        self,
        stream_config: EmulatorStreamConfig,
        hud_calibration: HudCalibration,
        model: HudImpalaActorCritic,
        *,
        input_mode: str | None = None,
    ) -> None:
        if model.config.telemetry_window > 1:
            raise ValueError("DirectEmulatorModelStream does not support windowed telemetry; use NativeBnnsPolicyRunner")
        if not _native_fast.available():
            raise RuntimeError("DirectEmulatorModelStream requires libdawn_fast")
        self.config = stream_config
        self.hud_calibration = hud_calibration
        self.input_mode = input_mode or stream_config.input_mode
        if self.input_mode not in {"atomic_unary", "stream"}:
            raise ValueError("input_mode must be atomic_unary or stream")

        self._lib = _native_fast.get_lib()
        self._prep = _native_fast.NativeHudPreprocessor(
            hud_calibration.screen_width,
            hud_calibration.screen_height,
            hud_calibration.fuel_roi,
            hud_calibration.rpm_roi,
            scene_w=160,
            scene_h=72,
            fuel_w=FUEL_SHAPE[2],
            fuel_h=FUEL_SHAPE[1],
            rpm_w=RPM_SHAPE[2],
            rpm_h=RPM_SHAPE[1],
        )
        self._runner = NativeBnnsPolicyRunner(model)
        self._has_telemetry = model.telemetry_encoder is not None
        self._tel_dim = model.config.telemetry_dim

        # Pre-allocated C-contiguous ring buffers (zero per-frame heap allocation).
        self._screen_stack = np.zeros((12, 72, 160), dtype=np.uint8)
        self._fuel_buf = np.zeros(FUEL_SHAPE, dtype=np.uint8)
        self._rpm_buf = np.zeros(RPM_SHAPE, dtype=np.uint8)
        self._tel_buf = np.zeros((max(1, self._tel_dim),), dtype=np.float32)
        self._out_logits = np.zeros((3,), dtype=np.float32)
        self._out_value = np.zeros((1,), dtype=np.float32)
        self._valid_frames = 0
        self._current_action = HCRAction.COAST

        # gRPC + MMAP resources
        self._channel = None
        self._stream_call = None
        self._raw_touch = None
        self._stream_input = None
        self._input_queue: queue.Queue | None = None
        self._input_future = None
        self._mmap_fd: int | None = None
        self._mmap_path: str | None = None
        self._mmap_obj: mmap.mmap | None = None
        self._mmap_arr: np.ndarray | None = None
        self._model_frame: np.ndarray | None = None
        self._source_view: np.ndarray | None = None
        self._source_rotation: int | None = None
        self._raw_payloads: dict[HCRAction, bytes] = {}
        self._raw_stream_payloads: dict[HCRAction, bytes] = {}
        self._metadata = (() if stream_config.authorization is None
                          else (("authorization", stream_config.authorization),))

    def connect(self) -> None:
        import grpc
        from .emulator_proto import (
            Image,
            ImageFormat,
            ImageTransport,
            InputEvent,
            RGB888,
            SERVICE,
            TRANSPORT_MMAP,
            TouchEvent,
        )

        cfg = self.config
        frame_bytes = cfg.width * cfg.height * 3
        fd, path = tempfile.mkstemp(prefix="dawn_direct_mm_", suffix=".raw")
        os.ftruncate(fd, frame_bytes + 4096)
        mm = mmap.mmap(fd, frame_bytes + 4096, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self._mmap_fd = fd
        self._mmap_path = path
        self._mmap_obj = mm
        source_width, source_height, _ = expected_stream_geometry(cfg)
        self._mmap_arr = np.frombuffer(mm, dtype=np.uint8, count=frame_bytes).reshape(
            source_height, source_width, 3)
        source_view = self._mmap_arr[::-1] if cfg.row_order == "bottom_up" else self._mmap_arr
        if cfg.rotate_quarter_turns:
            source_view = np.rot90(source_view, cfg.rotate_quarter_turns)
        self._source_view = source_view
        if source_view.shape == (cfg.height, cfg.width, 3) and source_view.flags.c_contiguous:
            self._model_frame = None
        else:
            self._model_frame = np.empty((cfg.height, cfg.width, 3), dtype=np.uint8)

        opts = [
            ("grpc.max_receive_message_length", frame_bytes + 65536),
            ("SingleThreadedUnaryStream", 1),
        ]
        self._channel = grpc.insecure_channel(cfg.endpoint, options=opts)
        grpc.channel_ready_future(self._channel).result(timeout=cfg.startup_timeout_seconds)

        def _make_touch_bytes(contacts: list[tuple[int, int, int, int]]) -> bytes:
            ev = TouchEvent(display=cfg.display)
            for ident, x, y, p in contacts:
                tx, ty = native_touch_point(cfg, x, y)
                ev.touches.add(identifier=ident, x=tx, y=ty, pressure=p)
            return ev.SerializeToString()

        self._raw_payloads = {
            HCRAction.COAST: _make_touch_bytes([(0, *cfg.accelerate, 0), (1, *cfg.brake_reverse, 0), (2, 0, 0, 0)]),
            HCRAction.ACCELERATE: _make_touch_bytes([(1, *cfg.brake_reverse, 0), (0, *cfg.accelerate, 1)]),
            HCRAction.BRAKE_REVERSE: _make_touch_bytes([(0, *cfg.accelerate, 0), (1, *cfg.brake_reverse, 1)]),
        }
        self._raw_stream_payloads = {
            act: InputEvent(touch_event=TouchEvent.FromString(raw)).SerializeToString()
            for act, raw in self._raw_payloads.items()
        }

        self._raw_touch = self._channel.unary_unary(
            SERVICE + "sendTouch",
            request_serializer=lambda b: b,
            response_deserializer=lambda b: b,
        )
        if self.input_mode == "stream":
            self._stream_input = self._channel.stream_unary(
                SERVICE + "streamInputEvent",
                request_serializer=lambda b: b,
                response_deserializer=lambda b: b,
            )
            q: queue.Queue = queue.Queue()
            self._input_queue = q
            def _gen():
                while True:
                    item = q.get()
                    if item is None:
                        return
                    yield item
            self._input_future = self._stream_input.future(_gen(), metadata=self._metadata)

        stream_rpc = self._channel.unary_stream(
            SERVICE + "streamScreenshot",
            request_serializer=ImageFormat.SerializeToString,
            response_deserializer=Image.FromString,
        )
        source_width, source_height, _ = expected_stream_geometry(cfg)
        req = ImageFormat(
            format=RGB888,
            width=source_width,
            height=source_height,
            display=cfg.display,
            transport=ImageTransport(channel=TRANSPORT_MMAP, handle=f"file://{path}"),
        )
        self._stream_call = stream_rpc(req, metadata=self._metadata)

    def step_raw_buffer(
        self,
        rgb_hwc: np.ndarray,
        telemetry: np.ndarray | None = None,
    ) -> tuple[HCRAction, np.ndarray, float]:
        """Run fused C NEON prep + 4-frame ring update + BNNS forward in ONE C call."""
        src = rgb_hwc if rgb_hwc.flags.c_contiguous else np.ascontiguousarray(rgb_hwc)
        tel_ptr = 0
        if self._has_telemetry:
            if telemetry is not None:
                np.copyto(self._tel_buf, telemetry)
            tel_ptr = self._tel_buf.ctypes.data
        self._lib.dawn_direct_prep_and_infer(
            self._prep.handle,
            self._runner.handle,
            src.ctypes.data,
            self._screen_stack.ctypes.data,
            self._fuel_buf.ctypes.data,
            self._rpm_buf.ctypes.data,
            tel_ptr,
            self._out_logits.ctypes.data,
            self._out_value.ctypes.data,
        )
        self._valid_frames = min(4, self._valid_frames + 1)
        action = HCRAction(int(np.argmax(self._out_logits)))
        return action, self._out_logits.copy(), float(self._out_value[0])

    def _model_input_frame(self) -> np.ndarray:
        if self._source_view is None:
            raise RuntimeError("connect() did not prepare a source frame")
        if self._model_frame is None:
            return self._source_view
        np.copyto(self._model_frame, self._source_view)
        return self._model_frame

    def dispatch_action(self, action: HCRAction, *, force: bool = False) -> None:
        """Dispatch pre-serialized atomic action packet with zero protobuf overhead."""
        if not force and action == self._current_action:
            return
        self._current_action = action
        if self.input_mode == "stream" and self._input_queue is not None:
            self._input_queue.put(self._raw_stream_payloads[action])
        elif self._raw_touch is not None:
            self._raw_touch(
                self._raw_payloads[action],
                timeout=self.config.rpc_timeout_seconds,
                metadata=self._metadata,
            )

    def benchmark_live_20hz(
        self,
        *,
        decisions: int = 60,
        frame_stride: int = 3,
        dry_run_release_only: bool = True,
    ) -> dict[str, Any]:
        """Run a real phase-locked 20 Hz benchmark on the live MMAP stream.

        When ``dry_run_release_only`` is True, sends safe pre-serialized COAST
        (release) packets so live emulator UI state is never disturbed.
        """
        if self._stream_call is None or self._mmap_arr is None:
            raise RuntimeError("call connect() before benchmark_live_20hz()")

        source_ages_ms: list[float] = []
        prep_infer_ms: list[float] = []
        dispatch_ms: list[float] = []
        total_host_ms: list[float] = []
        e2e_ms: list[float] = []
        action_intervals_ms: list[float] = []

        frame_idx = 0
        warmup_frames = 12
        last_dispatch_at: float | None = None

        for msg in self._stream_call:
            recv_wall = time.time()
            recv_mono = time.perf_counter()
            if msg.format.width == 0 or msg.timestampUs == 0:
                continue
            validate_stream_image_format(self.config, msg.format)
            rotation = int(msg.format.rotation.rotation)
            if self._source_rotation is None:
                self._source_rotation = rotation
            elif rotation != self._source_rotation:
                raise ValueError("source rotation changed or differs from calibration")
            frame_idx += 1
            if frame_idx <= warmup_frames:
                # Warm up history ring on initial frames
                self.step_raw_buffer(self._model_input_frame())
                continue
            if (frame_idx - warmup_frames) % frame_stride != 0:
                continue

            src_age = (recv_wall - msg.timestampUs / 1_000_000.0) * 1000.0
            t0 = time.perf_counter()
            action, _logits, _val = self.step_raw_buffer(self._model_input_frame())
            t1 = time.perf_counter()
            self.dispatch_action(HCRAction.COAST if dry_run_release_only else action, force=True)
            t2 = time.perf_counter()

            if last_dispatch_at is not None:
                action_intervals_ms.append((t2 - last_dispatch_at) * 1000.0)
            last_dispatch_at = t2

            pi_ms = (t1 - t0) * 1000.0
            d_ms = (t2 - t1) * 1000.0
            host_ms = (t2 - recv_mono) * 1000.0
            source_ages_ms.append(src_age)
            prep_infer_ms.append(pi_ms)
            dispatch_ms.append(d_ms)
            total_host_ms.append(host_ms)
            e2e_ms.append(src_age + host_ms)

            if len(e2e_ms) >= decisions:
                break

        def _stats(vals: list[float]) -> dict[str, float]:
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)),
                "p99": float(np.percentile(arr, 99)),
                "min": float(arr.min()),
                "max": float(arr.max()),
            }

        return {
            "decisions": len(e2e_ms),
            "input_mode": self.input_mode,
            "transport_channel": "mmap",
            "grpc_image_bytes_per_frame": 0,
            "source_to_mmap_ready_ms": _stats(source_ages_ms),
            "fused_prep_and_infer_ms": _stats(prep_infer_ms),
            "input_dispatch_ms": _stats(dispatch_ms),
            "total_host_compute_and_input_ms": _stats(total_host_ms),
            "e2e_source_to_input_ack_ms": _stats(e2e_ms),
            "action_interval_ms": _stats(action_intervals_ms) if action_intervals_ms else {},
        }

    def close(self) -> None:
        if self._raw_touch is not None and HCRAction.COAST in self._raw_payloads:
            try:
                self._raw_touch(self._raw_payloads[HCRAction.COAST], timeout=0.05, metadata=self._metadata)
            except Exception:
                pass
        if self._input_queue is not None:
            try:
                self._input_queue.put(None)
                if self._input_future is not None:
                    self._input_future.cancel()
            except Exception:
                pass
            self._input_queue = None
            self._input_future = None
        if self._stream_call is not None:
            try:
                self._stream_call.cancel()
            except Exception:
                pass
            self._stream_call = None
        if self._channel is not None:
            try:
                self._channel.close()
            except Exception:
                pass
            self._channel = None
        self._source_view = None
        self._model_frame = None
        self._mmap_arr = None
        self._source_rotation = None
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

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.close()


__all__ = ["DirectEmulatorModelStream"]
