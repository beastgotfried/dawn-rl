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


# Search windows for the red round close button, in pixels of a 540-wide frame. The UI
# scales with the screen width: popup cards hang from the top area, menus put the button
# at a fixed distance from the bottom edge. (x0, y0, x1, y1); bottom window is from the bottom.
_CLOSE_TOP_WINDOW = (440, 90, 540, 540)
_CLOSE_BOTTOM_WINDOW = (220, 95, 320, 0)


def find_close_button(rgb: np.ndarray) -> tuple[int, int] | None:
    """Return the centre of a visible red close button in frame pixels, or None.

    The button is a red disc (measured RGB about (183, 61, 60)) with a white cross, 42 to
    57 pixels wide at 540x1200. Red notification badges are at most 37 pixels wide, so the
    size test rejects them. Menus are closed only through this button, never by a blind tap.
    """
    height, width, _ = rgb.shape
    sx = sy = width / 540.0
    tx0, ty0, tx1, ty1 = _CLOSE_TOP_WINDOW
    bx0, from_bottom, bx1, _ = _CLOSE_BOTTOM_WINDOW
    windows = (
        (int(tx0 * sx), int(ty0 * sx), int(tx1 * sx), min(height, int(ty1 * sx))),
        (int(bx0 * sx), max(0, height - int(from_bottom * sx)), int(bx1 * sx), height),
    )
    for x0, y0, x1, y1 in windows:
        window = rgb[y0:y1, x0:x1].astype(np.int16)
        r, g, b = window[:, :, 0], window[:, :, 1], window[:, :, 2]
        red = ((r > 165) & (g < 95) & (b < 105) & (r - g > 90)).astype(np.uint8)
        # Each red blob is tested alone: popup art and badges can be red in the same window.
        count, _, stats, _ = cv2.connectedComponentsWithStats(red, 8)
        for label in range(1, count):
            left, top, box_w, box_h, area = (int(v) for v in stats[label])
            if not (38 <= box_w / sx <= 66 and 38 <= box_h / sx <= 66 and 0.8 <= box_w / box_h <= 1.25):
                continue
            box = window[top : top + box_h, left : left + box_w]
            white = ((box[:, :, 0] > 205) & (box[:, :, 1] > 205) & (box[:, :, 2] > 205)).mean()
            if area / (box_w * box_h) >= 0.28 and 0.08 <= white <= 0.40:
                return x0 + left + box_w // 2, y0 + top + box_h // 2
    return None


def tap_to_continue_point(rgb: np.ndarray) -> tuple[int, int] | None:
    """Return where to tap on a reward screen that shows TAP TO CONTINUE, in frame pixels, or None.

    The light-blue line sits 30 to 65 pixels above the bottom edge of a 540-wide frame.
    Measured on the live screen: text pixels about (109, 195, 248) cover 18% of the line
    and the dark-blue background about (4, 80, 161) covers 77% of it.
    """
    height, width, _ = rgb.shape
    scale = width / 540.0
    y0, y1 = height - int(65 * scale), height - int(30 * scale)
    line = rgb[y0:y1, int(150 * scale) : int(390 * scale)].astype(np.int16)
    r, g, b = line[:, :, 0], line[:, :, 1], line[:, :, 2]
    text = ((b > 230) & (g > 170) & (g < 235) & (r > 60) & (r < 140)).mean()
    background = ((b > 120) & (b < 200) & (g > 60) & (g < 130) & (r < 40)).mean()
    if text >= 0.08 and background >= 0.50:
        return width // 2, (y0 + y1) // 2
    return None


def sees_tap_to_continue(rgb: np.ndarray) -> bool:
    return tap_to_continue_point(rgb) is not None
