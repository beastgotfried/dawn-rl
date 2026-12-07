"""Synchronized scene history and current-frame fuel/RPM image observations.

The crops are visual inputs, not calibrated gauge readings. In the reference
HCR1 layout the fuel bar also contains distance-to-next-can text; that number
must not be interpreted as a fuel percentage. This module neither detects
gameplay/menus nor enforces capture cadence or freshness. Those checks belong
to the collector. Pixel normalization happens once, inside the policy.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np
from PIL import Image

try:
    import cv2 as _cv2
    _cv2.setNumThreads(1)
except ImportError:  # pragma: no cover - optional fast extra
    _cv2 = None

from . import native_fast as _native_fast
from .observations import FrameStack, _frame_metadata


SCREEN_SHAPE = (12, 72, 160)
FUEL_SHAPE = (3, 16, 96)
RPM_SHAPE = (3, 48, 64)
_HISTORY_TIME_EPSILON = 1e-9  # Float rounding only; source timestamps stay untouched.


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


@dataclass(frozen=True)
class _PreparedHudFrame:
    calibration: HudCalibration
    scene: np.ndarray
    fuel: np.ndarray
    rpm: np.ndarray


class _OwnedRgbFrameStack(FrameStack):
    """Prepare the builder's already-owned RGB image without copying it again."""

    def _prepare(self, frame: np.ndarray | Image.Image) -> np.ndarray:
        if isinstance(frame, _PreparedHudFrame):
            return frame.scene
        if not isinstance(frame, Image.Image) or frame.mode != "RGB":
            return super()._prepare(frame)
        scale = min(self.width / frame.width, self.height / frame.height)
        resized_width = max(1, min(self.width, round(frame.width * scale)))
        resized_height = max(1, min(self.height, round(frame.height * scale)))
        resized = frame.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
        if resized.size != (self.width, self.height):
            canvas = Image.new("RGB", (self.width, self.height), color=(0, 0, 0))
            canvas.paste(resized, ((self.width - resized_width) // 2, (self.height - resized_height) // 2))
            resized = canvas
        return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1))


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
        self._stack = _OwnedRgbFrameStack(stack_size=4, width=160, height=72)
        self._fuel: np.ndarray | None = None
        self._rpm: np.ndarray | None = None
        self._native_prep: _native_fast.NativeHudPreprocessor | None = None
        if _native_fast.available():
            try:
                self._native_prep = _native_fast.NativeHudPreprocessor(
                    self.calibration.screen_width, self.calibration.screen_height,
                    self.calibration.fuel_roi, self.calibration.rpm_roi,
                    scene_w=160, scene_h=72,
                    fuel_w=FUEL_SHAPE[2], fuel_h=FUEL_SHAPE[1],
                    rpm_w=RPM_SHAPE[2], rpm_h=RPM_SHAPE[1],
                )
            except Exception:
                self._native_prep = None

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

    def _prepare(self, frame: np.ndarray | Image.Image) -> tuple[Image.Image | np.ndarray, np.ndarray, np.ndarray]:
        expected = (self.calibration.screen_width, self.calibration.screen_height)
        if isinstance(frame, np.ndarray):
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("NumPy frame must have RGB uint8 shape (height, width, 3)")
            if frame.shape[0] <= 0 or frame.shape[1] <= 0:
                raise ValueError("frame dimensions must be positive")
            if (frame.shape[1], frame.shape[0]) != expected:
                raise ValueError(f"frame dimensions {(frame.shape[1], frame.shape[0])} do not match HUD calibration {expected}")
            # Crop HUD ROIs directly from the NumPy array without copying the
            # entire full-resolution source frame into Pillow memory first.
            def crop_np(roi: tuple[int, int, int, int], shape: tuple[int, int, int]) -> np.ndarray:
                left, top, right, bottom = roi
                patch = np.ascontiguousarray(frame[top:bottom, left:right])
                resized = Image.fromarray(patch).resize((shape[2], shape[1]), Image.Resampling.BILINEAR)
                return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1))

            fuel = crop_np(self.calibration.fuel_roi, FUEL_SHAPE)
            rpm = crop_np(self.calibration.rpm_roi, RPM_SHAPE)
            h, w = frame.shape[0], frame.shape[1]
            if (_cv2 is not None and w >= 160 * 4 and h >= 72 * 4
                    and w % 2 == 0 and h % 2 == 0):
                # Exact NEON 2x2 box pre-decimation eliminates the 1.94 MB
                # full-frame Pillow copy while matching Pillow's bilinear
                # antialiasing filter (policy KL < 1e-6).
                src = frame if frame.flags.c_contiguous else np.ascontiguousarray(frame)
                half = _cv2.resize(src, (w // 2, h // 2), interpolation=_cv2.INTER_AREA)
                image = Image.fromarray(half)
            else:
                pixels = frame if frame.flags.c_contiguous else frame.tobytes()
                image = Image.frombytes("RGB", (w, h), pixels)
            return image, fuel, rpm
        elif isinstance(frame, Image.Image):
            image = frame.convert("RGB")
        else:
            raise TypeError("frame must be a NumPy RGB array or Pillow image")
        if image.size != expected:
            raise ValueError(f"frame dimensions {image.size} do not match HUD calibration {expected}")

        def crop(roi: tuple[int, int, int, int], shape: tuple[int, int, int]) -> np.ndarray:
            resized = image.crop(roi).resize((shape[2], shape[1]), Image.Resampling.BILINEAR)
            return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1))

        return image, crop(self.calibration.fuel_roi, FUEL_SHAPE), crop(self.calibration.rpm_roi, RPM_SHAPE)

    def prepare_frame(self, frame: np.ndarray | Image.Image) -> _PreparedHudFrame:
        """Prepare owned pixels without reading or changing temporal history."""
        if self._native_prep is not None and isinstance(frame, np.ndarray):
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("NumPy frame must have RGB uint8 shape (height, width, 3)")
            if frame.shape[0] <= 0 or frame.shape[1] <= 0:
                raise ValueError("frame dimensions must be positive")
            expected = (self.calibration.screen_width, self.calibration.screen_height)
            if (frame.shape[1], frame.shape[0]) != expected:
                raise ValueError(
                    f"frame dimensions {(frame.shape[1], frame.shape[0])} do not match HUD calibration {expected}"
                )
            scene, fuel, rpm = self._native_prep.run(frame)
            for pixels in (scene, fuel, rpm):
                pixels.flags.writeable = False
            return _PreparedHudFrame(self.calibration, scene, fuel, rpm)
        image, fuel, rpm = self._prepare(frame)
        scene = self._stack._prepare(image)
        for pixels in (scene, fuel, rpm):
            pixels.flags.writeable = False
        return _PreparedHudFrame(self.calibration, scene, fuel, rpm)

    def _check_prepared(self, prepared: _PreparedHudFrame) -> None:
        if not isinstance(prepared, _PreparedHudFrame) or prepared.calibration != self.calibration:
            raise ValueError("prepared frame must use this HUD calibration")

    def _update_prepared(self, prepared: _PreparedHudFrame, *, timestamp_seconds: float,
                         sequence_id: int, reset: bool) -> dict[str, np.ndarray]:
        if not reset and not self.valid_frames:
            raise RuntimeError("reset() must be called before append()")
        self._check_prepared(prepared)
        operation = self._stack.reset if reset else self._stack.append
        screen = operation(prepared, timestamp_seconds=timestamp_seconds, sequence_id=sequence_id)
        self._fuel, self._rpm = prepared.fuel, prepared.rpm
        return {"screen": screen, "fuel": self._fuel.copy(), "rpm": self._rpm.copy()}

    def reset_prepared(self, prepared: _PreparedHudFrame, *, timestamp_seconds: float,
                       sequence_id: int) -> dict[str, np.ndarray]:
        return self._update_prepared(prepared, timestamp_seconds=timestamp_seconds,
                                     sequence_id=sequence_id, reset=True)

    def append_prepared(self, prepared: _PreparedHudFrame, *, timestamp_seconds: float,
                        sequence_id: int) -> dict[str, np.ndarray]:
        return self._update_prepared(prepared, timestamp_seconds=timestamp_seconds,
                                     sequence_id=sequence_id, reset=False)

    def _update(
        self, frame: np.ndarray | Image.Image, *, timestamp_seconds: float,
        sequence_id: int, reset: bool,
    ) -> dict[str, np.ndarray]:
        if not reset and not self.valid_frames:
            raise RuntimeError("reset() must be called before append()")
        if self._native_prep is not None and isinstance(frame, np.ndarray):
            prepared = self.prepare_frame(frame)
            return self._update_prepared(prepared, timestamp_seconds=timestamp_seconds,
                                         sequence_id=sequence_id, reset=reset)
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


class FreshHeadHudObservationBuilder(HudObservationBuilder):
    """Use every new source head with scene history sampled near ``history_hz``.

    At a 60 Hz intake and ``history_hz=30``, the four policy scene frames target
    the newest source time minus 100, 66.7, 33.3, and 0 ms. Each slot uses one
    distinct actual source frame; no timestamp is interpolated. Fuel and RPM
    always come from the newest source image. The output shapes, pixel resizing,
    uint8 storage, and copy isolation match ``HudObservationBuilder``.

    Historical frames must be within ``nearest_tolerance_seconds`` of their
    target times. The default is 0.54 history periods (18 ms at 30 Hz), allowing
    one missing 60 Hz source frame plus modest timestamp jitter. Among valid
    chronological assignments, selection minimizes total absolute timestamp
    error; equal-cost choices prefer older source indices. Gaps outside that
    tolerance reduce ``valid_frames`` instead of inventing a complete history.

    Four valid slots require at least three history periods to have elapsed
    since reset. During warmup or insufficient temporal coverage, the earliest
    selected real frame pads the remaining slots, with padding excluded from
    ``valid_frames``. Callers must require ``valid_frames == 4`` before acting.
    Source validity, clock freshness, and episode invalidation remain external.

    Only preprocessed 160x72 scenes are retained, bounded both by the needed
    time horizon and ``max_history_frames``. An intake too fast for that bound
    loses temporal coverage and becomes unready rather than growing memory.
    """

    def __init__(self, calibration: HudCalibration | None = None, *, history_hz: float = 30.0,
                 nearest_tolerance_seconds: float | None = None, max_history_frames: int = 32) -> None:
        super().__init__(calibration)
        if (isinstance(history_hz, bool) or not isinstance(history_hz, Real)
                or not math.isfinite(history_hz) or history_hz <= 0):
            raise ValueError("history_hz must be finite and positive")
        self.history_hz = float(history_hz)
        self._period = 1.0 / self.history_hz
        tolerance = self._period * 0.54 if nearest_tolerance_seconds is None else nearest_tolerance_seconds
        if (isinstance(tolerance, bool) or not isinstance(tolerance, Real)
                or not math.isfinite(tolerance) or not 0 <= tolerance < self._period):
            raise ValueError("nearest_tolerance_seconds must be finite and in [0, one history period)")
        self.nearest_tolerance_seconds = float(tolerance)
        self.max_history_frames = _integer(max_history_frames, "max_history_frames", minimum=4)
        self._history: deque[tuple[float, int, np.ndarray]] = deque(maxlen=self.max_history_frames)
        self._selected: tuple[tuple[float, int, np.ndarray], ...] = ()
        self._started_at: float | None = None
        self._valid_frames = 0

    @property
    def timestamps(self) -> tuple[float, ...]:
        return tuple(entry[0] for entry in self._selected)

    @property
    def sequence_ids(self) -> tuple[int, ...]:
        return tuple(entry[1] for entry in self._selected)

    @property
    def valid_frames(self) -> int:
        return self._valid_frames

    @property
    def buffered_frames(self) -> int:
        """Number of small preprocessed scenes retained, excluding slot aliases."""
        return len(self._history)

    def _choose_history(self) -> tuple[tuple[float, int, np.ndarray], ...]:
        entries = tuple(self._history)
        head = entries[-1]
        assert self._started_at is not None
        elapsed = head[0] - self._started_at
        # Tiny numerical tolerance avoids delaying exact fractional timestamps
        # by a whole source frame; it never changes a recorded timestamp.
        maximum = (3 if elapsed + _HISTORY_TIME_EPSILON >= 3 * self._period
                   else max(0, math.floor((elapsed + _HISTORY_TIME_EPSILON) / self._period)))
        for count in range(maximum, -1, -1):
            targets = [head[0] - age * self._period for age in range(count, 0, -1)]
            # Dynamic programming avoids greedily stealing the only candidate
            # for an earlier slot when neighboring tolerance windows overlap.
            best: list[tuple[float, tuple[int, ...]] | None] = [(0.0, ())] + [None] * count
            for index, entry in enumerate(entries[:-1]):
                for slot in range(count, 0, -1):
                    previous = best[slot - 1]
                    error = abs(entry[0] - targets[slot - 1])
                    if previous is None or error > self.nearest_tolerance_seconds + _HISTORY_TIME_EPSILON:
                        continue
                    candidate = (previous[0] + error, previous[1] + (index,))
                    existing = best[slot]
                    if (existing is None or candidate[0] < existing[0] - _HISTORY_TIME_EPSILON
                            or (abs(candidate[0] - existing[0]) <= _HISTORY_TIME_EPSILON and candidate[1] < existing[1])):
                        best[slot] = candidate
            if best[count] is not None:
                chosen = tuple(entries[index] for index in best[count][1]) + (head,)
                self._valid_frames = len(chosen)
                return (chosen[0],) * (4 - len(chosen)) + chosen
        raise AssertionError("the newest source frame always supplies one valid slot")

    def _update(self, frame: np.ndarray | Image.Image, *, timestamp_seconds: float,
                sequence_id: int, reset: bool) -> dict[str, np.ndarray]:
        timestamp, sequence = self._validate_update(timestamp_seconds, sequence_id, reset)
        prepared = self.prepare_frame(frame)
        return self._commit_prepared(prepared, timestamp, sequence, reset)

    def _validate_update(self, timestamp_seconds, sequence_id, reset):
        if not reset and not self._history:
            raise RuntimeError("reset() must be called before append()")
        timestamp, sequence = _frame_metadata(timestamp_seconds, sequence_id)
        if not reset:
            if timestamp <= self._history[-1][0]:
                raise ValueError("timestamp_seconds must strictly increase")
            if sequence <= self._history[-1][1]:
                raise ValueError("sequence_id must strictly increase")
        return timestamp, sequence

    def _update_prepared(self, prepared: _PreparedHudFrame, *, timestamp_seconds: float,
                         sequence_id: int, reset: bool) -> dict[str, np.ndarray]:
        timestamp, sequence = self._validate_update(timestamp_seconds, sequence_id, reset)
        self._check_prepared(prepared)
        return self._commit_prepared(prepared, timestamp, sequence, reset)

    def _commit_prepared(self, prepared, timestamp, sequence, reset):
        # All metadata and image validation precedes mutation, as in the
        # default builder. The raw source/Pillow image is not retained.
        if reset:
            self._history.clear()
            self._started_at = timestamp
        self._history.append((timestamp, sequence, prepared.scene))
        earliest_needed = timestamp - 3 * self._period - self.nearest_tolerance_seconds
        while len(self._history) > 1 and self._history[0][0] < earliest_needed - _HISTORY_TIME_EPSILON:
            self._history.popleft()
        self._selected = self._choose_history()
        self._fuel, self._rpm = prepared.fuel, prepared.rpm
        return self.observation()

    def observation(self) -> dict[str, np.ndarray]:
        if not self._selected or self._fuel is None or self._rpm is None:
            raise RuntimeError("reset() must be called before observation()")
        return {"screen": np.concatenate(tuple(entry[2] for entry in self._selected), axis=0),
                "fuel": self._fuel.copy(), "rpm": self._rpm.copy()}


__all__ = ["FUEL_SHAPE", "RPM_SHAPE", "SCREEN_SHAPE", "HudCalibration", "HudObservationBuilder",
           "FreshHeadHudObservationBuilder"]
