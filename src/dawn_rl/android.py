"""Small seam between the shot-level environment and an Android device.

The real game driver will eventually call the ``agent-device`` workflow on a
fixed emulator.  Keeping that driver behind :class:`DeviceTransport` lets us
test action conversion and trajectory bookkeeping without a live game, and
prevents device-specific coordinates from leaking into the RL policy.
"""

from __future__ import annotations

import base64
import math
import os
import subprocess
import time
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Callable, Protocol


def _whole_number(value: object, name: str, *, minimum: int = 0) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value != int(value)
        or value < minimum
    ):
        raise ValueError(f"{name} must be a finite whole number >= {minimum}")
    return int(value)


def _drive_duration(duration_ms: object) -> int:
    duration = _whole_number(duration_ms, "duration_ms", minimum=1)
    if duration > 10000:
        raise ValueError("duration_ms must be at most 10000")
    return duration


def _drive_point(point: object, name: str = "point") -> tuple[int, int]:
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise ValueError(f"{name} must contain x and y")
    return (
        _whole_number(point[0], f"{name}.x"),
        _whole_number(point[1], f"{name}.y"),
    )


@dataclass(frozen=True)
class SlingCalibration:
    """Screen calibration for a fixed emulator and game orientation.

    ``angle_degrees`` is the launch direction measured from the positive
    horizontal axis.  Android screen coordinates have their y axis pointing
    down, so the pullback endpoint is below the sling for an upward launch.
    """

    sling_x: float
    sling_y: float
    max_pullback_px: float
    screen_width: int
    screen_height: int

    def __post_init__(self) -> None:
        if self.screen_width <= 0 or self.screen_height <= 0:
            raise ValueError("screen dimensions must be positive")
        if self.max_pullback_px <= 0:
            raise ValueError("max_pullback_px must be positive")
        if not 0 <= self.sling_x <= self.screen_width:
            raise ValueError("sling_x must be inside the screen")
        if not 0 <= self.sling_y <= self.screen_height:
            raise ValueError("sling_y must be inside the screen")

    def pullback_for_shot(self, angle_degrees: float, power: float) -> tuple[int, int]:
        """Convert normalized shot parameters into a touch endpoint.

        The endpoint is rounded and clamped to the screen.  Validation here is
        deliberate: a malformed model response must never generate an
        off-screen or inverted gesture.
        """

        angle = float(angle_degrees)
        strength = float(power)
        if not math.isfinite(angle) or not 0.0 <= angle <= 90.0:
            raise ValueError("angle_degrees must be finite and in [0, 90]")
        if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
            raise ValueError("power must be finite and in [0, 1]")
        radians = math.radians(angle)
        radius = self.max_pullback_px * strength
        # A launch to the right/up is produced by pulling left/down.
        x = self.sling_x - radius * math.cos(radians)
        y = self.sling_y + radius * math.sin(radians)
        return (
            int(round(min(self.screen_width, max(0.0, x)))),
            int(round(min(self.screen_height, max(0.0, y)))),
        )


class DeviceTransport(Protocol):
    """Operations needed by the Android environment.

    A concrete implementation should use the approved ``agent-device``
    workflow for UI actions.  The protocol intentionally has no adb calls so
    the RL code remains usable with a mock transport and a future device
    connector.
    """

    def capture_screenshot(self, destination: str | Path) -> Path:
        ...

    def drag(self, start: tuple[int, int], end: tuple[int, int], duration_ms: int) -> None:
        ...

    def tap(self, point: tuple[int, int]) -> None:
        ...

    def hold(self, point: tuple[int, int], duration_ms: int) -> None:
        """Hold a control for ``duration_ms`` and then release it."""
        ...

    def wait(self, duration_ms: int) -> None:
        """Allow the game to advance with no control held."""
        ...


@dataclass
class AgentDeviceTransport:
    """Concrete transport for the approved ``agent-device`` workflow.

    The device session is created by ``device_open``. Set
    ``DAWN_RL_AGENT_DEVICE`` to the exact command path returned by that tool;
    the default ``agent-device`` name is useful when it is already on PATH.
    This class does not use adb or simctl.
    """

    binary: str | Path = field(
        default_factory=lambda: os.environ.get("DAWN_RL_AGENT_DEVICE", "agent-device")
    )
    timeout_seconds: float = 30.0
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run
    sleeper: Callable[[float], None] = time.sleep

    def _run(self, args: list[str]) -> str:
        command = [str(self.binary), *args]
        completed = self.runner(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(
                f"agent-device exited with {completed.returncode}: {detail}"
            )
        return completed.stdout

    def capture_screenshot(self, destination: str | Path) -> Path:
        path = Path(destination).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._run(["screenshot", str(path)])
        if not path.is_file():
            raise RuntimeError(f"agent-device did not create screenshot: {path}")
        return path

    def drag(self, start: tuple[int, int], end: tuple[int, int], duration_ms: int) -> None:
        if duration_ms <= 0:
            raise ValueError("duration_ms must be positive")
        dx = int(end[0]) - int(start[0])
        dy = int(end[1]) - int(start[1])
        self._run(
            [
                "gesture",
                "pan",
                str(int(start[0])),
                str(int(start[1])),
                str(dx),
                str(dy),
                str(int(duration_ms)),
            ]
        )

    def tap(self, point: tuple[int, int]) -> None:
        self._run(["press", str(int(point[0])), str(int(point[1]))])

    def hold(self, point: tuple[int, int], duration_ms: int) -> None:
        duration_ms = _drive_duration(duration_ms)
        point = _drive_point(point)
        self._run(
            [
                "longpress",
                str(int(point[0])),
                str(int(point[1])),
                str(int(duration_ms)),
            ]
        )

    def wait(self, duration_ms: int) -> None:
        self.sleeper(_drive_duration(duration_ms) / 1000.0)


@dataclass
class DryRunTransport:
    """Transport used in tests and calibration scripts.

    It records every action and writes a tiny valid PNG for callers that need
    a frame path.  It never touches a device.
    """

    frame_bytes: bytes = field(
        default_factory=lambda: base64.b64decode(
            # 1x1 transparent PNG
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
    )
    events: list[tuple[str, object]] = field(default_factory=list)

    def capture_screenshot(self, destination: str | Path) -> Path:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.frame_bytes)
        self.events.append(("screenshot", str(path)))
        return path

    def drag(self, start: tuple[int, int], end: tuple[int, int], duration_ms: int) -> None:
        if duration_ms <= 0:
            raise ValueError("duration_ms must be positive")
        self.events.append(("drag", {"start": start, "end": end, "duration_ms": duration_ms}))

    def tap(self, point: tuple[int, int]) -> None:
        self.events.append(("tap", point))

    def hold(self, point: tuple[int, int], duration_ms: int) -> None:
        duration_ms = _drive_duration(duration_ms)
        point = _drive_point(point)
        self.events.append(("hold", {"point": point, "duration_ms": duration_ms}))

    def wait(self, duration_ms: int) -> None:
        self.events.append(("wait", {"duration_ms": _drive_duration(duration_ms)}))


class SettledOutcomeDetector(Protocol):
    """Detect whether the physics has stopped changing between two frames."""

    def is_settled(self, previous_frame: str | Path, current_frame: str | Path) -> bool:
        ...


@dataclass(frozen=True)
class FrameDifferenceDetector:
    """Simple pixel-difference detector for the first device smoke test.

    It avoids an OpenCV dependency.  The production detector can replace this
    with a tracked-object or optical-flow implementation without changing the
    environment contract.
    """

    threshold: float = 0.01

    def __post_init__(self) -> None:
        if self.threshold < 0:
            raise ValueError("threshold must be nonnegative")

    def is_settled(self, previous_frame: str | Path, current_frame: str | Path) -> bool:
        import numpy as np
        from PIL import Image

        previous = np.asarray(Image.open(previous_frame).convert("L"), dtype=np.float32)
        current = np.asarray(Image.open(current_frame).convert("L"), dtype=np.float32)
        if previous.shape != current.shape:
            return False
        mean_delta = float(np.abs(previous - current).mean() / 255.0)
        return mean_delta <= self.threshold


def execute_shot(
    transport: DeviceTransport,
    calibration: SlingCalibration,
    *,
    angle_degrees: float,
    power: float,
    duration_ms: int = 250,
) -> tuple[int, int]:
    """Execute a calibrated drag and return the endpoint used."""

    endpoint = calibration.pullback_for_shot(angle_degrees, power)
    start = (int(round(calibration.sling_x)), int(round(calibration.sling_y)))
    transport.drag(start, endpoint, duration_ms)
    return endpoint


@dataclass(frozen=True)
class DriveButtonCalibration:
    """Fixed landscape coordinates for a two-button driving game.

    Hill Climb Racing exposes a left brake/reverse control and a right
    accelerator control. The coordinates are deliberately kept outside the
    policy so a calibration can be replaced when the emulator resolution or
    UI scale changes.
    """

    brake_reverse: tuple[int, int]
    accelerate: tuple[int, int]
    screen_width: int
    screen_height: int

    def __post_init__(self) -> None:
        width = _whole_number(self.screen_width, "screen_width", minimum=1)
        height = _whole_number(self.screen_height, "screen_height", minimum=1)
        for name, point in (
            ("brake_reverse", self.brake_reverse),
            ("accelerate", self.accelerate),
        ):
            x, y = _drive_point(point, name)
            if not 0 <= x < width or not 0 <= y < height:
                raise ValueError(f"{name} must be inside the screen")

    def point_for(self, action: object) -> tuple[int, int] | None:
        """Return the calibrated point for an action, or ``None`` for coast."""

        # Prefer an enum's symbolic name. ``HCRAction`` is an ``IntEnum``, so
        # looking only at ``.value`` would turn ACCELERATE into the ambiguous
        # string ``"1"``.
        symbolic_name = getattr(action, "name", None)
        value = symbolic_name if symbolic_name is not None else getattr(action, "value", action)
        normalized = str(value).strip().lower()
        if normalized in {"coast", "none", "idle", "0"}:
            return None
        if normalized in {"brake", "reverse", "brake_reverse", "left", "2"}:
            return tuple(map(int, self.brake_reverse))
        if normalized in {"accelerate", "accel", "throttle", "right", "1"}:
            return tuple(map(int, self.accelerate))
        raise ValueError(f"unknown drive action: {action!r}")


def execute_drive_action(
    transport: DeviceTransport,
    calibration: DriveButtonCalibration,
    action: object,
    *,
    duration_ms: int = 120,
) -> tuple[int, int] | None:
    """Hold the HCR control selected by ``action`` for one environment step.

    ``coast`` waits for the same duration without a touch event. Every action
    duration is a whole number of milliseconds in [1, 10000]. Device command
    and screenshot overhead remain additional wall-clock time in the live
    game; these intervals do not imply frame-exact emulator stepping.
    """

    duration_ms = _drive_duration(duration_ms)
    point = calibration.point_for(action)
    if point is not None:
        transport.hold(point, duration_ms)
    else:
        transport.wait(duration_ms)
    return point
