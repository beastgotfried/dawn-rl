"""Synchronized scene history and current-frame fuel/RPM image observations.

The crops are visual inputs, not calibrated gauge readings. In the reference
HCR1 layout the fuel bar also contains distance-to-next-can text; that number
must not be interpreted as a fuel percentage. This module neither detects
gameplay/menus nor enforces capture cadence or freshness. Those checks belong
to the collector. Pixel normalization happens once, inside the policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from PIL import Image

from .observations import FrameStack


SCREEN_SHAPE = (12, 72, 160)
FUEL_SHAPE = (3, 16, 96)
RPM_SHAPE = (3, 48, 64)


def _integer(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class HudCalibration:
    """Pixel ROIs for one verified screen layout, using exclusive right/bottom.

    Defaults refer to the captured 2400×1080 HCR1 landscape layout. Resolution
    changes require explicit replacement calibration; coordinates are never
    silently scaled. Equal resolution alone does not prove the layout is still
    valid after a game update, overlay, or a change of display settings.
    """

    screen_width: int = 2400
    screen_height: int = 1080
    fuel_roi: tuple[int, int, int, int] = (340, 12, 628, 78)
    rpm_roi: tuple[int, int, int, int] = (920, 800, 1230, 1076)

    def __post_init__(self) -> None:
        for name in ("screen_width", "screen_height"):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum=1))
        for name in ("fuel_roi", "rpm_roi"):
            raw = getattr(self, name)
            if not isinstance(raw, (tuple, list)) or len(raw) != 4:
                raise ValueError(f"{name} must contain (left, top, right, bottom)")
            roi = tuple(_integer(value, f"{name}[{index}]", minimum=0)
                        for index, value in enumerate(raw))
            left, top, right, bottom = roi
            if not (left < right <= self.screen_width and top < bottom <= self.screen_height):
                raise ValueError(f"{name} must be a nonempty rectangle inside the calibrated screen")
            object.__setattr__(self, name, roi)


class HudObservationBuilder:
    """Keep four RGB scene frames and two crops from the newest source frame.

    ``screen`` is chronological uint8 CHW history with shape ``(12, 72, 160)``.
    ``fuel`` and ``rpm`` are current-frame uint8 CHW crops with shapes
    ``(3, 16, 96)`` and ``(3, 48, 64)``. HUD crops are taken before downsampling
    the scene, then bilinearly resized to their fixed policy input dimensions.

    Every update uses one copied source image for all three inputs. Returned
    arrays are independent copies. Reset pads the four scene slots with the
    first image and exposes ``valid_frames=1``. Ordering metadata does not
    establish screen validity, frame freshness, or evenly spaced capture.
    This is a single-consumer utility; a shared collector must synchronize it.
    """

    def __init__(self, calibration: HudCalibration | None = None) -> None:
        if calibration is not None and not isinstance(calibration, HudCalibration):
            raise TypeError("calibration must be a HudCalibration")
        self.calibration = calibration if calibration is not None else HudCalibration()
        self._stack = FrameStack(stack_size=4, width=160, height=72)
        self._fuel: np.ndarray | None = None
        self._rpm: np.ndarray | None = None

    @property
    def timestamps(self) -> tuple[float, ...]:
        """Scene timestamps including reset padding, oldest first."""
        return self._stack.timestamps

    @property
    def sequence_ids(self) -> tuple[int, ...]:
        return self._stack.sequence_ids

    @property
    def valid_frames(self) -> int:
        return self._stack.valid_frames

    @property
    def hud_timestamp_seconds(self) -> float | None:
        """Shared timestamp of both HUD crops and the newest scene frame."""
        return self.timestamps[-1] if self.timestamps else None

    @property
    def hud_sequence_id(self) -> int | None:
        """Shared sequence ID of both HUD crops and the newest scene frame."""
        return self.sequence_ids[-1] if self.sequence_ids else None

    def _prepare(self, frame: np.ndarray | Image.Image) -> tuple[Image.Image, np.ndarray, np.ndarray]:
        if isinstance(frame, np.ndarray):
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("NumPy frame must have RGB uint8 shape (height, width, 3)")
            if frame.shape[0] <= 0 or frame.shape[1] <= 0:
                raise ValueError("frame dimensions must be positive")
            # Make one stable source for the full scene and both crops.
            image = Image.fromarray(frame.copy())
        elif isinstance(frame, Image.Image):
            image = frame.convert("RGB")
        else:
            raise TypeError("frame must be a NumPy RGB array or Pillow image")
        expected = (self.calibration.screen_width, self.calibration.screen_height)
        if image.size != expected:
            raise ValueError(f"frame dimensions {image.size} do not match HUD calibration {expected}")

        def crop(roi: tuple[int, int, int, int], shape: tuple[int, int, int]) -> np.ndarray:
            resized = image.crop(roi).resize((shape[2], shape[1]), Image.Resampling.BILINEAR)
            return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1))

        return image, crop(self.calibration.fuel_roi, FUEL_SHAPE), crop(self.calibration.rpm_roi, RPM_SHAPE)

    def _update(
        self, frame: np.ndarray | Image.Image, *, timestamp_seconds: float,
        sequence_id: int, reset: bool,
    ) -> dict[str, np.ndarray]:
        if not reset and not self.valid_frames:
            raise RuntimeError("reset() must be called before append()")
        image, fuel, rpm = self._prepare(frame)
        # FrameStack validates metadata and prepares the scene before changing
        # history. Prepared HUD crops are committed only after that succeeds.
        operation = self._stack.reset if reset else self._stack.append
        screen = operation(image, timestamp_seconds=timestamp_seconds, sequence_id=sequence_id)
        self._fuel, self._rpm = fuel, rpm
        return {"screen": screen, "fuel": fuel.copy(), "rpm": rpm.copy()}

    def reset(
        self, frame: np.ndarray | Image.Image, *, timestamp_seconds: float,
        sequence_id: int,
    ) -> dict[str, np.ndarray]:
        """Start an episode, replacing scene history and both current crops."""
        return self._update(frame, timestamp_seconds=timestamp_seconds, sequence_id=sequence_id, reset=True)

    def append(
        self, frame: np.ndarray | Image.Image, *, timestamp_seconds: float,
        sequence_id: int,
    ) -> dict[str, np.ndarray]:
        """Append a newer frame and atomically replace both synchronized crops."""
        return self._update(frame, timestamp_seconds=timestamp_seconds, sequence_id=sequence_id, reset=False)

    def observation(self) -> dict[str, np.ndarray]:
        """Return independent copies of all policy inputs."""
        if self._fuel is None or self._rpm is None:
            raise RuntimeError("reset() must be called before observation()")
        return {"screen": self._stack.observation(), "fuel": self._fuel.copy(), "rpm": self._rpm.copy()}


__all__ = ["FUEL_SHAPE", "RPM_SHAPE", "SCREEN_SHAPE", "HudCalibration", "HudObservationBuilder"]
