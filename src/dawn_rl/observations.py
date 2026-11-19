"""In-memory RGB preprocessing and timestamped history for the visual policy.

This module never captures the device or infers telemetry. Callers provide
frames from their capture backend and timestamps from one consistent clock.
The initial frame is repeated to fill the tensor at reset; ``valid_frames``
distinguishes that padding from a real history of separate observations.
"""

from __future__ import annotations

from collections import deque
import math
from numbers import Integral, Real

import numpy as np
from PIL import Image


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _frame_metadata(timestamp_seconds: object, sequence_id: object) -> tuple[float, int]:
    if isinstance(timestamp_seconds, bool) or not isinstance(timestamp_seconds, Real):
        raise ValueError("timestamp_seconds must be a finite real number")
    try:
        timestamp = float(timestamp_seconds)
    except (OverflowError, ValueError) as error:
        raise ValueError("timestamp_seconds must be a finite real number") from error
    if not math.isfinite(timestamp):
        raise ValueError("timestamp_seconds must be a finite real number")
    if isinstance(sequence_id, bool) or not isinstance(sequence_id, Integral) or sequence_id < 0:
        raise ValueError("sequence_id must be a nonnegative integer")
    return timestamp, int(sequence_id)


class FrameStack:
    """Build chronological channel-first image histories without disk I/O.

    NumPy input must be RGB ``uint8`` with shape ``(height, width, 3)``.
    Pillow images are converted to RGB. Each frame is resized with bilinear
    filtering and centred on a black canvas when its aspect ratio differs
    from the requested output size; geometry is never stretched to fit.

    The default observation is ``uint8`` of shape ``(12, 72, 160)``: four
    frames, oldest to newest, with RGB channels adjacent for each frame.
    Pixel normalization belongs to the policy and is not applied here.

    ``append`` requires strictly increasing timestamps and sequence IDs.
    Sequence gaps are allowed because a live stream may drop frames. This
    check cannot establish freshness or regular frame spacing by itself;
    those are responsibilities of the capture/control loop. Equal image
    pixels are allowed when a newly captured frame shows a stationary scene.
    """

    def __init__(self, *, stack_size: int = 4, width: int = 160, height: int = 72) -> None:
        self.stack_size = _positive_integer(stack_size, "stack_size")
        self.width = _positive_integer(width, "width")
        self.height = _positive_integer(height, "height")
        self._frames: deque[np.ndarray] = deque(maxlen=self.stack_size)
        self._timestamps: deque[float] = deque(maxlen=self.stack_size)
        self._sequence_ids: deque[int] = deque(maxlen=self.stack_size)
        self._valid_frames = 0

    @property
    def timestamps(self) -> tuple[float, ...]:
        """Timestamp of every tensor slot, including any reset padding."""

        return tuple(self._timestamps)

    @property
    def sequence_ids(self) -> tuple[int, ...]:
        """Sequence ID of every tensor slot, including any reset padding."""

        return tuple(self._sequence_ids)

    @property
    def valid_frames(self) -> int:
        """Number of real captures currently represented, excluding padding."""

        return self._valid_frames

    def _prepare(self, frame: np.ndarray | Image.Image) -> np.ndarray:
        if isinstance(frame, np.ndarray):
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("NumPy frame must have RGB uint8 shape (height, width, 3)")
            if frame.shape[0] <= 0 or frame.shape[1] <= 0:
                raise ValueError("frame dimensions must be positive")
            image = Image.fromarray(frame)
        elif isinstance(frame, Image.Image):
            image = frame.convert("RGB")
        else:
            raise TypeError("frame must be a NumPy RGB array or Pillow image")
        if image.width <= 0 or image.height <= 0:
            raise ValueError("frame dimensions must be positive")

        scale = min(self.width / image.width, self.height / image.height)
        resized_width = max(1, min(self.width, round(image.width * scale)))
        resized_height = max(1, min(self.height, round(image.height * scale)))
        resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.width, self.height), color=(0, 0, 0))
        canvas.paste(resized, ((self.width - resized_width) // 2, (self.height - resized_height) // 2))
        return np.ascontiguousarray(np.asarray(canvas, dtype=np.uint8).transpose(2, 0, 1))

    def reset(
        self,
        frame: np.ndarray | Image.Image,
        *,
        timestamp_seconds: float,
        sequence_id: int,
    ) -> np.ndarray:
        """Begin a new episode, filling missing history with its first frame.

        Validation completes before replacing any existing history. Reset
        allows timestamps and sequence IDs to restart at a new origin.
        """

        timestamp, sequence = _frame_metadata(timestamp_seconds, sequence_id)
        prepared = self._prepare(frame)
        self._frames = deque([prepared] * self.stack_size, maxlen=self.stack_size)
        self._timestamps = deque([timestamp] * self.stack_size, maxlen=self.stack_size)
        self._sequence_ids = deque([sequence] * self.stack_size, maxlen=self.stack_size)
        self._valid_frames = 1
        return self.observation()

    def append(
        self,
        frame: np.ndarray | Image.Image,
        *,
        timestamp_seconds: float,
        sequence_id: int,
    ) -> np.ndarray:
        """Add a newer capture, discarding the oldest tensor slot.

        Invalid metadata or images leave the existing history unchanged.
        """

        if not self._frames:
            raise RuntimeError("reset() must be called before append()")
        timestamp, sequence = _frame_metadata(timestamp_seconds, sequence_id)
        if timestamp <= self._timestamps[-1]:
            raise ValueError("timestamp_seconds must strictly increase")
        if sequence <= self._sequence_ids[-1]:
            raise ValueError("sequence_id must strictly increase")
        prepared = self._prepare(frame)
        self._frames.append(prepared)
        self._timestamps.append(timestamp)
        self._sequence_ids.append(sequence)
        self._valid_frames = min(self.stack_size, self._valid_frames + 1)
        return self.observation()

    def observation(self) -> np.ndarray:
        """Return a new contiguous tensor; consumer mutation cannot alter history."""

        if not self._frames:
            raise RuntimeError("reset() must be called before observation()")
        return np.concatenate(tuple(self._frames), axis=0)


__all__ = ["FrameStack"]
