"""Turn a gameplay video file into the same step format that the live runtime gives the model.

Live: a 60 Hz stream, a history of frames about 33 ms apart, and one decision every 100 ms
on the newest `frame_stack` history frames. Here: the video is resampled to the history
rate, each frame goes through the same crop, mask and resize, and one step is emitted per
control period. A video with another shape than the device screen is stretched to it; the
stretch factor is returned so that the caller can refuse a video that does not fit.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import SubwayEnvConfig
from .vision import preprocess_observation


@dataclass(frozen=True)
class VideoSteps:
    screens: np.ndarray  # (N, 3 * frame_stack, H, W) uint8
    gameplay: np.ndarray  # (N,) bool: the HUD of a live run is on screen at this step
    source_fps: float
    vertical_stretch: float  # 1.0 when the video has the device aspect ratio


def pause_button_visible(canvas: np.ndarray, roi: tuple[int, int, int, int], *, ref_width: int, ref_height: int) -> bool:
    """True when the pause button of a live run is at its place: white bars on a blue or yellow body.

    Videos show a yellow button in some game states (seen in a Las Vegas video), so the
    live detector, which needs blue, is too strict here. Measured: white 0.11 to 0.15,
    body colour 0.54 to 0.81 of the button area.
    """
    height, width, _ = canvas.shape
    x0, y0, x1, y1 = roi
    patch = canvas[y0 * height // ref_height : y1 * height // ref_height, x0 * width // ref_width : x1 * width // ref_width].astype(np.int16)
    r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    white = ((r > 200) & (g > 200) & (b > 200)).mean()
    blue = ((b > 150) & (b > r + 40)).mean()
    yellow = ((r > 180) & (g > 140) & (b < 120)).mean()
    return bool(0.05 <= white <= 0.35 and max(blue, yellow) >= 0.45)


def gameplay_runs(gameplay: np.ndarray, *, min_steps: int) -> list[tuple[int, int]]:
    """Return [start, stop) step ranges of unbroken gameplay that are long enough to use."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, flag in enumerate(list(gameplay) + [False]):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if index - start >= min_steps:
                runs.append((start, index))
            start = None
    return runs


def video_to_steps(
    path: str | Path,
    config: SubwayEnvConfig,
    *,
    game_rect: tuple[float, float, float, float] | None = None,
    control_hz: float = 10.0,
    history_hz: float = 30.0,
    start_seconds: float = 0.0,
    max_seconds: float | None = None,
) -> VideoSteps:
    """Read a video and return model-input steps. `game_rect` is (x, y, w, h) as frame fractions."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not 10.0 <= source_fps <= 240.0:
        raise ValueError(f"Unusable frame rate {source_fps} in {path}")
    ticks_per_step = int(round(history_hz / control_hz))
    canvas_w, canvas_h = config.transport.capture_width, config.transport.capture_height
    frame_stack = config.observation.frame_stack
    history: deque[np.ndarray] = deque(maxlen=frame_stack)
    screens: list[np.ndarray] = []
    gameplay: list[bool] = []
    stretch = 1.0

    source_index = -1
    frame: np.ndarray | None = None
    tick = int(round(start_seconds * history_hz))
    last_tick = None if max_seconds is None else tick + int(round(max_seconds * history_hz))
    try:
        while last_tick is None or tick < last_tick:
            wanted = int(round(tick * source_fps / history_hz))
            while source_index < wanted:
                ok, bgr = capture.read()
                if not ok:
                    frame = None
                    break
                source_index += 1
                frame = bgr
            if frame is None:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if game_rect is not None:
                height, width, _ = rgb.shape
                x, y, w, h = game_rect
                rgb = rgb[int(y * height) : int((y + h) * height), int(x * width) : int((x + w) * width)]
            stretch = (canvas_h / canvas_w) / (rgb.shape[0] / rgb.shape[1])
            canvas = cv2.resize(rgb, (canvas_w, canvas_h), interpolation=cv2.INTER_AREA)
            history.append(preprocess_observation(canvas, config.observation))
            if len(history) == frame_stack and tick % ticks_per_step == 0:
                screens.append(np.concatenate(list(history), axis=0))
                gameplay.append(
                    pause_button_visible(canvas, config.detection.pause_roi, ref_width=canvas_w, ref_height=canvas_h)
                )
            tick += 1
    finally:
        capture.release()
    if not screens:
        raise ValueError(f"No steps could be read from {path}")
    return VideoSteps(
        screens=np.stack(screens).astype(np.uint8),
        gameplay=np.asarray(gameplay, dtype=bool),
        source_fps=source_fps,
        vertical_stretch=float(stretch),
    )
