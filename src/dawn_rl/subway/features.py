"""Domain-invariant 3-lane perspective feature extractor for Subway Surfers.

Calibrated to avoid:
- Jake's grounded head/cap overlapping depth band d=0 (bands end at y <= 670 on 540x1200)
- Tunnel/sky arch false train hits at d=5 (bands start at y >= 435)
- Android overlay occlusion inside the guard ROI (y in [0.74h, 0.815h], strictly above overlay)
- Full-frame int16 copies (slices ROIs first, running in < 1.0 ms/frame).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

NUM_LANES = 3
NUM_DEPTH_BINS = 6
CELL_CHANNELS = 4  # [train_prob, low_barrier_prob, high_barrier_prob, coin_prob]
PLAYER_FEATURES = 6  # [lane_L, lane_C, lane_R, is_jumping, is_rolling, guard_close]
ACTION_FEATURES = 5  # previous action one-hot: [NOOP, LEFT, RIGHT, JUMP, ROLL]
SINGLE_STEP_FEATURE_DIM = PLAYER_FEATURES + (NUM_LANES * NUM_DEPTH_BINS * CELL_CHANNELS) + ACTION_FEATURES  # 83

# Strictly above Jake's grounded head (y >= 700) and below the tunnel arch (y <= 430)
_DEPTH_BANDS_540x1200: tuple[tuple[int, int], ...] = (
    (618, 670),  # d=0: immediate (~0.15-0.30s ahead, above Jake's head)
    (572, 618),  # d=1: close (~0.35-0.55s)
    (532, 572),  # d=2: near-mid (~0.60-0.85s)
    (496, 532),  # d=3: mid (~0.90-1.15s)
    (464, 496),  # d=4: mid-far (~1.20-1.50s)
    (435, 464),  # d=5: far (~1.55-1.90s, below tunnel arch)
)


@dataclass(frozen=True)
class LaneFeatureSummary:
    lane_probs: tuple[float, float, float]
    estimated_lane: int
    visual_confident: bool
    guard_close: float
    grid: np.ndarray  # shape (NUM_LANES, NUM_DEPTH_BINS, CELL_CHANNELS), float32 in [0, 1]


def _lane_x_bounds(
    lane_idx: int,
    y_mid: float,
    camera_lane_offset: float,
    width: int = 540,
    height: int = 1200,
) -> tuple[int, int]:
    """Return perspective-projected horizontal pixel span [x0, x1) for a lane and depth y."""
    y_norm = np.clip((y_mid / float(height) - 0.362) / (0.558 - 0.362), 0.0, 1.0)
    lane_w = (0.148 + 0.165 * y_norm) * width
    vanish_x = (0.490 - 0.045 * camera_lane_offset) * width
    near_center_x = (0.500 - 0.145 * camera_lane_offset) * width
    center_x = vanish_x + (near_center_x - vanish_x) * y_norm
    lane_offset = float(lane_idx - 1)
    cx = center_x + lane_offset * lane_w
    # Narrower outer-lane half-width avoids dark sidewalk/building bleed
    half = (0.34 if lane_idx != 1 else 0.39) * lane_w
    x0 = max(0, min(width - 2, int(round(cx - half))))
    x1 = max(x0 + 1, min(width, int(round(cx + half))))
    return x0, x1


def estimate_player_lane_and_guard(
    rgb: np.ndarray,
    *,
    fallback_lane: int = 1,
) -> tuple[tuple[float, float, float], int, bool, float]:
    """Detect Jake's lane from his white hoodie and guard proximity above the overlay band."""
    h, w, _ = rgb.shape

    # Symmetric hoodie ROI excluding left boost icons & right edge (x in [0.22w, 0.78w], y in [0.60h, 0.815h])
    x0, x1 = int(0.22 * w), int(0.78 * w)
    y0, y1 = int(0.60 * h), int(0.815 * h)
    patch = rgb[y0:y1, x0:x1].astype(np.int16)
    r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    hood = (r > 215) & (g > 208) & (b > 190) & (np.abs(r - g) < 25) & (np.abs(r - b) < 40)
    hood_count = int(hood.sum())
    min_hood_px = max(30, int(0.00018 * h * w))

    if hood_count >= min_hood_px:
        cx_norm = (float(np.where(hood)[1].mean()) + x0) / float(w)
        if cx_norm < 0.42:
            lane = 0
        elif cx_norm > 0.58:
            lane = 2
        else:
            lane = 1
        # Sharp likelihood with clear lane centers (0.34, 0.50, 0.66) eliminates the old dead zone
        dists = np.array([abs(cx_norm - 0.34), abs(cx_norm - 0.50), abs(cx_norm - 0.66)], dtype=np.float32)
        logits = -dists / 0.055
        logits -= logits.max()
        probs_arr = np.exp(logits)
        probs_arr /= probs_arr.sum()
        lane_probs = (float(probs_arr[0]), float(probs_arr[1]), float(probs_arr[2]))
        visual_confident = float(probs_arr.max()) >= 0.65
    else:
        lane = int(np.clip(fallback_lane, 0, 2))
        lane_probs = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        visual_confident = False

    # Guard olive-green shoulders strictly ABOVE the Android overlay band (y in [0.74h, 0.815h])
    gy0, gy1 = int(0.74 * h), int(0.815 * h)
    gx0, gx1 = int(0.18 * w), int(0.82 * w)
    gp = rgb[gy0:gy1, gx0:gx1].astype(np.int16)
    gr, gg, gb = gp[:, :, 0], gp[:, :, 1], gp[:, :, 2]
    guard_mask = (gr > 105) & (gg > 110) & (gb < 60) & (np.abs(gr - gg) < 35)
    guard_close = float(np.clip(guard_mask.mean() / 0.06, 0.0, 1.0))
    return lane_probs, lane, visual_confident, guard_close


def extract_lane_grid(
    rgb: np.ndarray,
    *,
    fallback_lane: int = 1,
    is_jumping: bool = False,
) -> LaneFeatureSummary:
    """Extract normalized 3-lane x 6-depth obstacle & coin probabilities from a live frame."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {rgb.shape}")
    h, w, _ = rgb.shape
    lane_probs, est_lane, visual_conf, guard_close = estimate_player_lane_and_guard(
        rgb, fallback_lane=fallback_lane
    )
    # Use discrete verified lane for stable camera projection (prevents noisy camera-shift bleed)
    proj_lane = est_lane if visual_conf else int(np.clip(fallback_lane, 0, 2))
    cam_offset = float(proj_lane - 1)

    grid = np.zeros((NUM_LANES, NUM_DEPTH_BINS, CELL_CHANNELS), dtype=np.float32)

    for d_idx, (ry0, ry1) in enumerate(_DEPTH_BANDS_540x1200):
        y0 = max(0, min(h - 2, int(round(ry0 * h / 1200.0))))
        y1 = max(y0 + 1, min(h, int(round(ry1 * h / 1200.0))))
        y_mid = 0.5 * (y0 + y1)
        for lane_idx in range(NUM_LANES):
            x0, x1 = _lane_x_bounds(lane_idx, y_mid, cam_offset, width=w, height=h)
            patch = rgb[y0:y1, x0:x1].astype(np.int16)
            r = patch[:, :, 0]
            g = patch[:, :, 1]
            b = patch[:, :, 2]

            # 1. Gold coins: bright warm yellow-orange
            coin_mask = (r > 205) & (g > 135) & (g < 235) & (b < 75) & (r > b + 135)
            coin_frac = float(coin_mask.mean())

            # 2. Striped red-and-white barriers: require BOTH red+white AND horizontal stripe
            # alternation so Jake's cap/hoodie or magnet flashes never false-trigger barriers.
            bright_red = (r > 165) & (r > g + 75) & (r > b + 75)
            pure_white = (r > 205) & (g > 205) & (b > 205) & (np.abs(r - b) < 35)
            red_frac = float(bright_red.mean())
            white_frac = float(pure_white.mean())
            # Ignore Jake's mid-air head entering d=0..1 in his own lane
            suppress_player = is_jumping and lane_idx == proj_lane and d_idx <= 1
            barrier_strength = 0.0
            if not suppress_player and red_frac >= 0.04 and white_frac >= 0.04:
                # Count red <-> white horizontal transitions across columns
                cls_map = np.zeros_like(r, dtype=np.int8)
                cls_map[bright_red] = 1
                cls_map[pure_white] = 2
                transitions = ((cls_map[:, 1:] != cls_map[:, :-1]) & (cls_map[:, 1:] > 0) & (cls_map[:, :-1] > 0)).mean()
                if transitions >= 0.008 or (red_frac >= 0.14 and white_frac >= 0.14):
                    barrier_strength = min(1.0, 4.5 * min(red_frac, white_frac) + 12.0 * float(transitions))

            low_bar = 0.0
            high_bar = 0.0
            if barrier_strength > 0.10:
                ph = patch.shape[0]
                mid_row = max(1, ph // 2)
                stripe = bright_red | pure_white
                top_s = float(stripe[:mid_row].mean())
                bot_s = float(stripe[mid_row:].mean())
                if top_s > bot_s * 1.25:
                    high_bar = barrier_strength
                    low_bar = 0.20 * barrier_strength
                else:
                    low_bar = barrier_strength
                    high_bar = 0.20 * barrier_strength

            # 3. Clear rail-bed floor vs solid train body (excluding bright pickup starbursts)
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
            crimson_train = (r > 70) & (g < 48) & (b < 70) & (r > g + 35)
            purple_train = (sat > 72) & (b > 112) & (g < 98)
            dark_train = mx < 64
            # Train windows are warm yellow without blowing out to pure white starbursts
            yellow_window = (r > 195) & (r < 248) & (g > 165) & (g < 235) & (b < 115) & (~coin_mask)
            train_mask = crimson_train | purple_train | dark_train | yellow_window
            clear_frac = float(track_floor.mean())
            train_frac = float(train_mask.mean())
            non_clear = max(0.0, 1.0 - clear_frac - coin_frac - barrier_strength)
            train_prob = float(np.clip(1.60 * train_frac + 0.35 * max(0.0, non_clear - 0.45), 0.0, 1.0))
            if barrier_strength > 0.30 or suppress_player:
                train_prob *= 0.20

            grid[lane_idx, d_idx, 0] = train_prob
            grid[lane_idx, d_idx, 1] = float(np.clip(low_bar, 0.0, 1.0))
            grid[lane_idx, d_idx, 2] = float(np.clip(high_bar, 0.0, 1.0))
            grid[lane_idx, d_idx, 3] = float(np.clip(coin_frac * 5.0, 0.0, 1.0))

    return LaneFeatureSummary(
        lane_probs=lane_probs,
        estimated_lane=est_lane,
        visual_confident=visual_conf,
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
