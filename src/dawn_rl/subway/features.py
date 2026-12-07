"""Domain-invariant 3-lane perspective feature extractor for Subway Surfers sim-to-real."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# Shared layout constants used by BOTH SubwaySimEnv and live Android SubwaySurfersEnv(obs_mode="features")
NUM_LANES = 3
NUM_DEPTH_BINS = 6
CELL_CHANNELS = 4  # [train_prob, low_barrier_prob, high_barrier_prob, coin_prob]
PLAYER_FEATURES = 6  # [lane_L, lane_C, lane_R, is_jumping, is_rolling, guard_close]
ACTION_FEATURES = 5  # previous action one-hot: [NOOP, LEFT, RIGHT, JUMP, ROLL]
SINGLE_STEP_FEATURE_DIM = PLAYER_FEATURES + (NUM_LANES * NUM_DEPTH_BINS * CELL_CHANNELS) + ACTION_FEATURES  # 83

# Vertical depth bands in 540x1200 portrait coordinates (near -> far, y_bottom -> y_top).
# Strictly below the y~390 horizon line so tunnel/sky background never triggers false train hits.
_DEPTH_BANDS_540x1200: tuple[tuple[int, int], ...] = (
    (685, 770),  # d=0: very close (~0.20s)
    (610, 685),  # d=1: close (~0.45s)
    (545, 610),  # d=2: near-mid (~0.75s)
    (490, 545),  # d=3: mid (~1.10s)
    (442, 490),  # d=4: mid-far (~1.45s)
    (400, 442),  # d=5: far (~1.85s)
)


@dataclass(frozen=True)
class LaneFeatureSummary:
    lane_probs: tuple[float, float, float]
    estimated_lane: int
    guard_close: float
    grid: np.ndarray  # shape (NUM_LANES, NUM_DEPTH_BINS, CELL_CHANNELS), float32 in [0, 1]


def _lane_x_bounds(
    lane_idx: int,
    y_mid: float,
    camera_lane_offset: float,
    width: int = 540,
    height: int = 1200,
) -> tuple[int, int]:
    """Return perspective-projected horizontal pixel span [x0, x1) for a given lane and depth y."""
    # Normalized depth t in [0, 1] from far horizon (y=400) to near player (y=770)
    y_norm = np.clip((y_mid / float(height) - 0.333) / (0.642 - 0.333), 0.0, 1.0)
    # Calibrated on real 540x1200 frames: lane width grows from ~76px (far) to ~180px (near)
    lane_w = (0.140 + 0.215 * y_norm) * width
    # Camera shifts slightly opposite to Jake's lane
    vanish_x = (0.485 - 0.055 * camera_lane_offset) * width
    near_center_x = (0.500 - 0.165 * camera_lane_offset) * width
    center_x = vanish_x + (near_center_x - vanish_x) * y_norm
    lane_offset = float(lane_idx - 1)  # -1=LEFT, 0=CENTER, +1=RIGHT
    cx = center_x + lane_offset * lane_w
    half = 0.42 * lane_w
    x0 = max(0, min(width - 2, int(round(cx - half))))
    x1 = max(x0 + 1, min(width, int(round(cx + half))))
    return x0, x1


def estimate_player_lane_and_guard(
    rgb: np.ndarray,
    *,
    fallback_lane: int = 1,
) -> tuple[tuple[float, float, float], int, float]:
    """Detect Jake's lane (0=L, 1=C, 2=R) from his white hoodie + guard proximity at bottom."""
    h, w, _ = rgb.shape
    arr = rgb.astype(np.int16, copy=False)

    # Jake's white hoodie ROI excludes the left boost icons (x in [0.22w, 0.84w], y in [0.60h, 0.82h])
    x0, x1 = int(0.22 * w), int(0.84 * w)
    y0, y1 = int(0.60 * h), int(0.82 * h)
    patch = arr[y0:y1, x0:x1]
    r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    hood = (r > 215) & (g > 208) & (b > 190) & (np.abs(r - g) < 25) & (np.abs(r - b) < 40)
    hood_count = int(hood.sum())
    if hood_count >= 120:
        cx_norm = (float(np.where(hood)[1].mean()) + x0) / float(w)
        if cx_norm < 0.42:
            lane = 0
        elif cx_norm > 0.58:
            lane = 2
        else:
            lane = 1
        # Soft probability peaks around 0.34 (left), 0.50 (center), 0.66 (right)
        dists = np.array([abs(cx_norm - 0.34), abs(cx_norm - 0.50), abs(cx_norm - 0.66)], dtype=np.float32)
        logits = -dists / 0.08
        logits -= logits.max()
        probs_arr = np.exp(logits)
        probs_arr /= probs_arr.sum()
        lane_probs = (float(probs_arr[0]), float(probs_arr[1]), float(probs_arr[2]))
    else:
        lane = int(np.clip(fallback_lane, 0, 2))
        lane_probs = (1.0 if lane == 0 else 0.0, 1.0 if lane == 1 else 0.0, 1.0 if lane == 2 else 0.0)

    # Guard olive-green jacket in bottom-center strip y in [0.74h, 0.98h]
    gy0, gy1 = int(0.74 * h), int(0.98 * h)
    gx0, gx1 = int(0.15 * w), int(0.85 * w)
    gp = arr[gy0:gy1, gx0:gx1]
    gr, gg, gb = gp[:, :, 0], gp[:, :, 1], gp[:, :, 2]
    guard_mask = (gr > 105) & (gg > 110) & (gb < 60) & (np.abs(gr - gg) < 35)
    guard_close = float(np.clip(guard_mask.mean() / 0.08, 0.0, 1.0))
    return lane_probs, lane, guard_close


def extract_lane_grid(
    rgb: np.ndarray,
    *,
    fallback_lane: int = 1,
) -> LaneFeatureSummary:
    """Extract normalized 3-lane x 6-depth obstacle & coin probabilities from a live frame."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb.shape}")
    h, w, _ = rgb.shape
    lane_probs, est_lane, guard_close = estimate_player_lane_and_guard(rgb, fallback_lane=fallback_lane)
    cam_offset = float(lane_probs[2] - lane_probs[0])  # in [-1, +1]

    arr = rgb.astype(np.int16, copy=False)
    grid = np.zeros((NUM_LANES, NUM_DEPTH_BINS, CELL_CHANNELS), dtype=np.float32)

    for d_idx, (ry0, ry1) in enumerate(_DEPTH_BANDS_540x1200):
        y0 = max(0, min(h - 2, int(round(ry0 * h / 1200.0))))
        y1 = max(y0 + 1, min(h, int(round(ry1 * h / 1200.0))))
        y_mid = 0.5 * (y0 + y1)
        for lane_idx in range(NUM_LANES):
            x0, x1 = _lane_x_bounds(lane_idx, y_mid, cam_offset, width=w, height=h)
            patch = arr[y0:y1, x0:x1]
            r = patch[:, :, 0]
            g = patch[:, :, 1]
            b = patch[:, :, 2]

            # 1. Gold coins: bright warm yellow-orange
            coin_mask = (r > 205) & (g > 135) & (g < 235) & (b < 75) & (r > b + 135)
            coin_frac = float(coin_mask.mean())

            # 2. Red-and-white striped barriers (both low jump barriers & high roll barriers)
            bright_red = (r > 165) & (r > g + 75) & (r > b + 75)
            pure_white = (r > 205) & (g > 205) & (b > 205) & (np.abs(r - b) < 35)
            red_frac = float(bright_red.mean())
            white_frac = float(pure_white.mean())
            barrier_strength = min(1.0, 4.0 * min(red_frac, white_frac) + 1.5 * (red_frac * (white_frac > 0.03)))

            # Split low vs high barrier by vertical center of red-white stripes inside the cell:
            # High roll barriers hang in the upper 60% of the cell with clear legs/floor underneath.
            low_bar = 0.0
            high_bar = 0.0
            if barrier_strength > 0.08:
                ph = patch.shape[0]
                mid_row = max(1, ph // 2)
                stripe = bright_red | pure_white
                top_s = float(stripe[:mid_row].mean())
                bot_s = float(stripe[mid_row:].mean())
                if top_s > bot_s * 1.25:
                    high_bar = barrier_strength
                    low_bar = 0.25 * barrier_strength
                else:
                    low_bar = barrier_strength
                    high_bar = 0.25 * barrier_strength

            # 3. Clear rail-bed floor vs solid train body
            # Clear track floor has moderate mauve/purple gravel + neutral metallic rails + brown sleepers:
            # R in [70..155], G in [45..125], B in [80..170], NOT deep dark crimson/navy train wall,
            # NOT bright yellow locomotive window/headlight.
            mx = np.maximum(np.maximum(r, g), b)
            mn = np.minimum(np.minimum(r, g), b)
            sat = mx - mn
            track_floor = (
                (r >= 68) & (r <= 165)
                & (g >= 45) & (g <= 145)
                & (b >= 78) & (b <= 180)
                & (sat <= 72)
                & (b + 15 >= r)
            )
            # Explicit train body signatures:
            # (a) dark crimson/maroon boxcar wall (R > 70, G < 48, B < 70)
            # (b) vivid purple/blue train side or roof (sat > 68, B > 110, G < 105)
            # (c) dark navy/shadow train wall (mx < 68)
            # (d) bright yellow train window/headlight (R > 195, G > 165, B < 125, not coin)
            crimson_train = (r > 70) & (g < 48) & (b < 70) & (r > g + 35)
            purple_train = (sat > 68) & (b > 110) & (g < 105)
            dark_train = mx < 68
            yellow_window = (r > 195) & (g > 165) & (b < 125) & (~coin_mask)
            train_mask = crimson_train | purple_train | dark_train | yellow_window
            clear_frac = float(track_floor.mean())
            train_frac = float(train_mask.mean())
            non_clear = max(0.0, 1.0 - clear_frac - coin_frac - barrier_strength)
            train_prob = float(np.clip(1.65 * train_frac + 0.40 * max(0.0, non_clear - 0.40), 0.0, 1.0))
            if barrier_strength > 0.35:
                train_prob *= 0.25

            grid[lane_idx, d_idx, 0] = train_prob
            grid[lane_idx, d_idx, 1] = float(np.clip(low_bar, 0.0, 1.0))
            grid[lane_idx, d_idx, 2] = float(np.clip(high_bar, 0.0, 1.0))
            grid[lane_idx, d_idx, 3] = float(np.clip(coin_frac * 5.0, 0.0, 1.0))

    return LaneFeatureSummary(
        lane_probs=lane_probs,
        estimated_lane=est_lane,
        guard_close=guard_close,
        grid=grid,
    )


def pack_feature_vector(
    lane_probs: tuple[float, float, float],
    *,
    is_jumping: float,
    is_rolling: float,
    guard_close: float,
    grid: np.ndarray,
    prev_action: int,
) -> np.ndarray:
    """Pack player state + 3x6x4 obstacle grid + previous action into an 83-float vector."""
    vec = np.zeros(SINGLE_STEP_FEATURE_DIM, dtype=np.float32)
    vec[0] = float(lane_probs[0])
    vec[1] = float(lane_probs[1])
    vec[2] = float(lane_probs[2])
    vec[3] = float(np.clip(is_jumping, 0.0, 1.0))
    vec[4] = float(np.clip(is_rolling, 0.0, 1.0))
    vec[5] = float(np.clip(guard_close, 0.0, 1.0))
    flat_grid = np.asarray(grid, dtype=np.float32).reshape(-1)
    vec[6 : 6 + flat_grid.size] = np.clip(flat_grid, 0.0, 1.0)
    act_idx = int(prev_action)
    if 0 <= act_idx < ACTION_FEATURES:
        vec[6 + flat_grid.size + act_idx] = 1.0
    return vec
