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
