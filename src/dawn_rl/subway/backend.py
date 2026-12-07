"""Android emulator gRPC transport and fake test backend for Subway Surfers."""
from __future__ import annotations

from dataclasses import dataclass
import glob
from pathlib import Path
import time
from typing import Protocol

import numpy as np

from .config import SubwayTransportConfig


class SubwayBackendError(RuntimeError):
    """Raised when the emulator transport fails to capture or dispatch input."""


class SubwayBackend(Protocol):
    def capture_frame(self) -> tuple[np.ndarray, float]:
        """Return (RGB uint8 HxWx3 frame, monotonic capture timestamp)."""
        ...

    def swipe(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        *,
        steps: int = 8,
        duration_seconds: float = 0.065,
    ) -> None:
        ...

    def tap(self, x: int, y: int, *, hold_seconds: float = 0.03) -> None:
        ...

    def double_tap(self, x: int, y: int) -> None:
        ...

    def close(self) -> None:
        ...


def discover_emulator_grpc_token() -> str | None:
    """Read the newest running Android emulator gRPC JWT token on macOS/Linux."""
    candidates = [
        *glob.glob(str(Path.home() / "Library/Caches/TemporaryItems/avd/running/pid_*.ini")),
        *glob.glob("/tmp/android-*/avd/running/pid_*.ini"),
        *glob.glob(str(Path.home() / ".android/avd/running/pid_*.ini")),
    ]
    existing = [Path(p) for p in candidates if Path(p).is_file()]
    if not existing:
        return None
    existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for ini_path in existing:
        try:
            for line in ini_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("grpc.token="):
                    tok = line.split("=", 1)[1].strip()
                    if tok:
                        return f"Bearer {tok}"
        except OSError:
            continue
    return None


def resolve_grpc_authorization(config: SubwayTransportConfig) -> str:
    if config.auto_discover_token:
        discovered = discover_emulator_grpc_token()
        if discovered:
            if config.authorization_file:
                auth_path = Path(config.authorization_file)
                auth_path.parent.mkdir(parents=True, exist_ok=True)
                auth_path.write_text(discovered + "\n", encoding="utf-8")
            return discovered
    if config.authorization_file:
        auth_path = Path(config.authorization_file)
        if auth_path.is_file():
            raw = auth_path.read_text(encoding="utf-8").strip()
            if raw:
                return raw if raw.startswith("Bearer ") else f"Bearer {raw}"
    raise SubwayBackendError(
        "No Android emulator gRPC token found. Boot the emulator or provide transport.authorization_file."
    )


class SubwayGrpcBackend:
    """Low-latency Android emulator gRPC backend for portrait Subway Surfers."""

    def __init__(self, config: SubwayTransportConfig) -> None:
        import grpc
        from .. import emulator_proto as ep

        self.config = config
        self._ep = ep
        self._authorization = resolve_grpc_authorization(config)
        self._metadata = (("authorization", self._authorization),)
        self._channel = grpc.insecure_channel(
            config.endpoint,
            options=[
                ("grpc.max_receive_message_length", 32 * 1024 * 1024),
                ("grpc.keepalive_time_ms", 10_000),
            ],
        )
        self._get_shot = self._channel.unary_unary(
            ep.SERVICE + "getScreenshot",
            request_serializer=ep.ImageFormat.SerializeToString,
            response_deserializer=ep.Image.FromString,
        )
        self._send_touch = self._channel.unary_unary(
            ep.SERVICE + "sendTouch",
            request_serializer=ep.TouchEvent.SerializeToString,
            response_deserializer=lambda payload: payload,
        )
        self._fmt = ep.ImageFormat(
            format=ep.RGB888,
            width=config.capture_width,
            height=config.capture_height,
        )
        self._closed = False

    def capture_frame(self) -> tuple[np.ndarray, float]:
        if self._closed:
            raise SubwayBackendError("Backend is closed")
        img = self._get_shot(
            self._fmt,
            metadata=self._metadata,
            timeout=self.config.rpc_timeout_seconds,
        )
        captured_at = time.monotonic()
        w = int(img.format.width)
        h = int(img.format.height)
        expected = w * h * 3
        if len(img.image) != expected or w <= 0 or h <= 0:
            raise SubwayBackendError(
                f"Invalid RGB888 frame geometry: {w}x{h}, bytes={len(img.image)}"
            )
        arr = np.frombuffer(img.image, dtype=np.uint8).reshape((h, w, 3)).copy()
        return arr, captured_at

    def swipe(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        *,
        steps: int = 8,
        duration_seconds: float = 0.065,
    ) -> None:
        if self._closed:
            raise SubwayBackendError("Backend is closed")
        ep = self._ep
        dt = duration_seconds / max(steps, 1)
        for i in range(steps + 1):
            t = i / float(steps)
            # 1px orthogonal alternation guarantees Android evdev emits both X and Y axes
            # on every touch sample so Unity's gesture detector never drops axis-aligned swipes.
            jx = i % 2
            jy = (i + 1) % 2
            x = max(0, min(self.config.display_width - 1, int(round(x0 + (x1 - x0) * t)) + jx))
            y = max(0, min(self.config.display_height - 1, int(round(y0 + (y1 - y0) * t)) + jy))
            ev = ep.TouchEvent(display=self.config.display)
            ev.touches.add(identifier=0, x=x, y=y, pressure=1 if i < steps else 0)
            self._send_touch(ev, metadata=self._metadata, timeout=self.config.rpc_timeout_seconds)
            if i < steps:
                time.sleep(dt)

    def tap(self, x: int, y: int, *, hold_seconds: float = 0.03) -> None:
        if self._closed:
            raise SubwayBackendError("Backend is closed")
        ep = self._ep
        ev_down = ep.TouchEvent(display=self.config.display)
        ev_down.touches.add(identifier=0, x=int(x), y=int(y), pressure=1)
        self._send_touch(ev_down, metadata=self._metadata, timeout=self.config.rpc_timeout_seconds)
        time.sleep(hold_seconds)
        ev_up = ep.TouchEvent(display=self.config.display)
        ev_up.touches.add(identifier=0, x=int(x), y=int(y), pressure=0)
        self._send_touch(ev_up, metadata=self._metadata, timeout=self.config.rpc_timeout_seconds)

    def double_tap(self, x: int, y: int) -> None:
        self.tap(x, y, hold_seconds=0.025)
        time.sleep(0.065)
        self.tap(x, y, hold_seconds=0.025)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._channel.close()


@dataclass
class FakeSubwayBackend:
    """Deterministic in-memory Subway Surfers backend for unit tests and check_env."""

    crash_after_steps: int = 8
    capture_width: int = 540
    capture_height: int = 1200
    _state: str = "results"
    _steps_in_run: int = 0
    _frame_counter: int = 0
    _clock: float = 100.0
    _closed: bool = False
    actions_log: list[tuple[str, tuple[int, ...]]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.actions_log is None:
            self.actions_log = []

    def _make_frame(self) -> np.ndarray:
        h, w = self.capture_height, self.capture_width
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        # Moving stripe so gameplay frames have realistic frame-to-frame motion
        offset = (self._frame_counter * 17) % 180
        frame[250 + offset : 320 + offset, 120:420] = (90, 60, 150)
        if self._state == "gameplay":
            # Blue rounded pause button with white vertical bars at (18..74, 80..136)
            frame[80:136, 18:74] = (65, 165, 225)
            frame[92:124, 30:40] = (250, 250, 250)
            frame[92:124, 52:62] = (250, 250, 250)
        elif self._state == "revive":
            frame[510:740, 45:495] = (248, 248, 248)
        elif self._state == "high_score":
            frame[100:400, 20:520] = (245, 165, 15)
        elif self._state == "results":
            frame[1112:1172, 350:505] = (80, 205, 65)
            frame[510:740, 45:495] = (248, 248, 248)
        return frame

    def capture_frame(self) -> tuple[np.ndarray, float]:
        self._frame_counter += 1
        self._clock += 0.05
        if self._state == "gameplay":
            self._steps_in_run += 1
            if self._steps_in_run > self.crash_after_steps:
                self._state = "revive"
        return self._make_frame(), self._clock

    def swipe(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        *,
        steps: int = 8,
        duration_seconds: float = 0.065,
    ) -> None:
        self.actions_log.append(("swipe", (x0, y0, x1, y1)))

    def tap(self, x: int, y: int, *, hold_seconds: float = 0.03) -> None:
        self.actions_log.append(("tap", (x, y)))
        if self._state == "revive":
            self._state = "results"
        elif self._state in ("results", "high_score", "title"):
            self._state = "gameplay"
            self._steps_in_run = 0
            self._frame_counter = 0

    def double_tap(self, x: int, y: int) -> None:
        self.actions_log.append(("double_tap", (x, y)))

    def reset_state(self) -> None:
        self._steps_in_run = 0
        self._frame_counter = 0

    def close(self) -> None:
        self._closed = True
