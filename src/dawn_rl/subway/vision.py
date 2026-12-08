"""Fast deterministic screen-state detection and image preprocessing for Subway Surfers."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import cv2
import numpy as np

from .config import SubwayDetectionConfig, SubwayObservationConfig


class SubwayScreenState(str, Enum):
    GAMEPLAY = "gameplay"
    RESULTS = "results"
    REVIVE = "revive"
    HIGH_SCORE = "high_score"
    TITLE = "title"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ScreenReading:
    state: SubwayScreenState
    pause_blue_fraction: float
    pause_white_fraction: float
    play_green_fraction: float
    revive_white_fraction: float
    high_score_orange_fraction: float


def _scale_roi(
    roi: tuple[int, int, int, int],
    height: int,
    width: int,
    ref_width: int = 540,
    ref_height: int = 1200,
) -> tuple[int, int, int, int]:
    sx = width / float(ref_width)
    sy = height / float(ref_height)
    x0 = max(0, min(width - 1, int(round(roi[0] * sx))))
    y0 = max(0, min(height - 1, int(round(roi[1] * sy))))
    x1 = max(x0 + 1, min(width, int(round(roi[2] * sx))))
    y1 = max(y0 + 1, min(height, int(round(roi[3] * sy))))
    return x0, y0, x1, y1


class SubwayScreenDetector:
    """Pixel-based screen state classifier calibrated on Subway Surfers v3.72.10."""

    def __init__(
        self,
        config: SubwayDetectionConfig | None = None,
        *,
        ref_width: int = 540,
        ref_height: int = 1200,
    ) -> None:
        self.config = config or SubwayDetectionConfig()
        self.ref_width = ref_width
        self.ref_height = ref_height

    def classify(self, rgb: np.ndarray) -> ScreenReading:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb.shape}")
        h, w, _ = rgb.shape
        arr = rgb.astype(np.int16, copy=False)
        cfg = self.config

        px0, py0, px1, py1 = _scale_roi(cfg.pause_roi, h, w, self.ref_width, self.ref_height)
        pb = arr[py0:py1, px0:px1]
        pause_blue = float(((pb[:, :, 2] > 165) & (pb[:, :, 1] > 105) & (pb[:, :, 0] < 125)).mean())
        pause_white = float(((pb[:, :, 0] > 225) & (pb[:, :, 1] > 225) & (pb[:, :, 2] > 225)).mean())

        gx0, gy0, gx1, gy1 = _scale_roi(cfg.play_green_roi, h, w, self.ref_width, self.ref_height)
        pl = arr[gy0:gy1, gx0:gx1]
        play_green = float(
            ((pl[:, :, 1] > 140) & (pl[:, :, 1] > pl[:, :, 0] + 35) & (pl[:, :, 1] > pl[:, :, 2] + 55)).mean()
        )

        rx0, ry0, rx1, ry1 = _scale_roi(cfg.revive_card_roi, h, w, self.ref_width, self.ref_height)
        rc = arr[ry0:ry1, rx0:rx1]
        revive_white = float(((rc[:, :, 0] > 235) & (rc[:, :, 1] > 235) & (rc[:, :, 2] > 235)).mean())

        hx0, hy0, hx1, hy1 = _scale_roi(cfg.high_score_roi, h, w, self.ref_width, self.ref_height)
        hs = arr[hy0:hy1, hx0:hx1]
        high_score_orange = float(
            ((hs[:, :, 0] > 215) & (hs[:, :, 1] > 120) & (hs[:, :, 1] < 210) & (hs[:, :, 2] < 60)).mean()
        )

        if pause_blue >= cfg.pause_blue_min and pause_white >= cfg.pause_white_min:
            state = SubwayScreenState.GAMEPLAY
        elif play_green >= cfg.play_green_min:
            state = SubwayScreenState.RESULTS
        elif high_score_orange >= cfg.high_score_orange_min:
            state = SubwayScreenState.HIGH_SCORE
        elif revive_white >= cfg.revive_white_min:
            state = SubwayScreenState.REVIVE
        else:
            state = SubwayScreenState.TITLE

        return ScreenReading(
            state=state,
            pause_blue_fraction=pause_blue,
            pause_white_fraction=pause_white,
            play_green_fraction=play_green,
            revive_white_fraction=revive_white,
            high_score_orange_fraction=high_score_orange,
        )


def preprocess_observation(rgb: np.ndarray, config: SubwayObservationConfig) -> np.ndarray:
    """Crop HUD margins, mask the Android overlay band without changing crop scale, and return CHW uint8."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb.shape}")
    h, _, _ = rgb.shape
    y0 = int(round(h * config.crop_top_fraction))
    y1 = max(y0 + 1, h - int(round(h * config.crop_bottom_fraction)))
    cropped = rgb[y0:y1]
    if config.mask_overlay_band is not None:
        m0 = max(0, int(round(h * config.mask_overlay_band[0])) - y0)
        m1 = min(cropped.shape[0], int(round(h * config.mask_overlay_band[1])) - y0)
        if m1 > m0:
            cropped = cropped.copy()
            cropped[m0:m1, :, :] = 0
    resized = cv2.resize(
        cropped,
        (config.obs_width, config.obs_height),
        interpolation=cv2.INTER_AREA,
    )
    if config.grayscale:
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
        return np.expand_dims(gray.astype(np.uint8, copy=False), axis=0)
    return np.ascontiguousarray(np.transpose(resized, (2, 0, 1)), dtype=np.uint8)


def compute_frame_motion(prev_obs: np.ndarray, curr_obs: np.ndarray) -> float:
    """Mean absolute pixel delta in [0, 255] between two single-frame observations."""
    return float(np.abs(curr_obs.astype(np.int16) - prev_obs.astype(np.int16)).mean())


# Search windows for the red round close button, in 540x1200 capture pixels (x0, y0, x1, y1):
# the top-right corner of a popup card, and the bottom centre of a full-screen menu.
_CLOSE_BUTTON_WINDOWS: tuple[tuple[int, int, int, int], ...] = ((440, 170, 540, 540), (220, 1105, 320, 1200))


def find_close_button(rgb: np.ndarray) -> tuple[int, int] | None:
    """Return the centre of a visible red close button in frame pixels, or None.

    The button is a red disc (measured RGB about (183, 61, 60)) with a white cross, 42 to
    57 pixels wide at 540x1200. Red notification badges are at most 37 pixels wide, so the
    size test rejects them. Menus are closed only through this button, never by a blind tap.
    """
    height, width, _ = rgb.shape
    sx, sy = width / 540.0, height / 1200.0
    for wx0, wy0, wx1, wy1 in _CLOSE_BUTTON_WINDOWS:
        x0, y0, x1, y1 = int(wx0 * sx), int(wy0 * sy), int(wx1 * sx), int(wy1 * sy)
        window = rgb[y0:y1, x0:x1].astype(np.int16)
        r, g, b = window[:, :, 0], window[:, :, 1], window[:, :, 2]
        red = (r > 165) & (g < 95) & (b < 105) & (r - g > 90)
        if int(red.sum()) < 300 * sx * sy:
            continue
        rows = np.flatnonzero(red.sum(axis=1) >= 4)
        cols = np.flatnonzero(red.sum(axis=0) >= 4)
        if rows.size == 0 or cols.size == 0:
            continue
        top, bottom, left, right = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
        box_h, box_w = (bottom - top) / sy, (right - left) / sx
        if not (38 <= box_w <= 66 and 38 <= box_h <= 66 and 0.8 <= box_w / box_h <= 1.25):
            continue
        box = window[top:bottom, left:right]
        white = ((box[:, :, 0] > 205) & (box[:, :, 1] > 205) & (box[:, :, 2] > 205)).mean()
        red_fill = red[top:bottom, left:right].mean()
        if red_fill >= 0.35 and 0.08 <= white <= 0.40:
            return x0 + (left + right) // 2, y0 + (top + bottom) // 2
    return None


TAP_TO_CONTINUE_XY_540x1200 = (270, 1152)


def sees_tap_to_continue(rgb: np.ndarray) -> bool:
    """True on a reward screen that shows the light-blue TAP TO CONTINUE line at the bottom.

    Measured on the live screen: text pixels about (109, 195, 248) cover 18% of the line
    and the dark-blue background about (4, 80, 161) covers 77% of it.
    """
    height, width, _ = rgb.shape
    sx, sy = width / 540.0, height / 1200.0
    line = rgb[int(1135 * sy) : int(1170 * sy), int(150 * sx) : int(390 * sx)].astype(np.int16)
    r, g, b = line[:, :, 0], line[:, :, 1], line[:, :, 2]
    text = ((b > 230) & (g > 170) & (g < 235) & (r > 60) & (r < 140)).mean()
    background = ((b > 120) & (b < 200) & (g > 60) & (g < 130) & (r < 40)).mean()
    return bool(text >= 0.08 and background >= 0.50)
