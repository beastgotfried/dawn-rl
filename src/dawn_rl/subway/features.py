"""Domain-invariant 3-lane perspective feature extractor for Subway Surfers.

Calibrated to avoid:
- Jake's grounded head/cap overlapping depth band d=0 (bands end at y <= 670 on 540x1200)
- Tunnel/sky arch false train hits at d=5 (bands start at y >= 435)
- Android overlay occlusion inside the guard ROI (y in [0.74h, 0.815h], strictly above overlay)
- Full-frame int16 copies (slices ROIs first, running in < 1.0 ms/frame).
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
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


def reference_canvas(rgb: np.ndarray) -> np.ndarray:
    """Return the frame on the 9:20 canvas that all geometry in this module is calibrated for.

    The game keeps its horizontal field of view, so a 9:16 screen shows the centre rows of
    the 9:20 picture at the same pixel scale (checked on live 1080x1920 frames: the lane
    lines fall on the rails). A shorter frame is padded with black rows above and below; a
    taller one is cropped. Only the HUD does not follow this rule: it is anchored to the edges.
    """
    height, width, _ = rgb.shape
    target = int(round(width * 20.0 / 9.0))
    if abs(height - target) <= 0.02 * target:
        return rgb
    if height > target:
        top = (height - target) // 2
        return rgb[top : top + target]
    canvas = np.zeros((target, width, 3), dtype=rgb.dtype)
    top = (target - height) // 2
    canvas[top : top + height] = rgb
    return canvas


@dataclass(frozen=True)
class LaneFeatureSummary:
    lane_probs: tuple[float, float, float]
    estimated_lane: int
    visual_confident: bool
    guard_close: float
    grid: np.ndarray  # shape (NUM_LANES, NUM_DEPTH_BINS, CELL_CHANNELS), float32 in [0, 1]
    # The runner is on a ramp or on a train roof (the surface under its feet is not track).
    on_roof: bool = False
    # Per lane: (top row, bottom row) of a run-up ramp on the 1200-row canvas, or None.
    ramp_extents: tuple[tuple[int, int] | None, ...] = (None, None, None)
    # Nearest roof gap at depth 0..2, or None when the elevated route continues.
    roof_gap_depth: int | None = None


# Lane geometry measured from the rails on 270 live frames (Hough lines on the rail colour):
# all rails meet at one point; next to it the lane centres are 0.60 px apart per row; the
# camera follows 75% of the runner's lane shift. Values are for the 540x1200 canvas.
_VANISH_X = 248.0 / 540.0
_VANISH_Y = 347.0 / 1200.0
_LANE_SPACING_PER_ROW = 0.60
_CAMERA_FOLLOW = 0.75
_CELL_HALF_WIDTH = 0.36  # share of the lane spacing; the rails are at 0.25

LANE_GEOMETRY = "rails"  # "legacy" keeps the first hand-set model, for the A/B only


def _lane_x_bounds(
    lane_idx: int,
    y_mid: float,
    camera_lane_offset: float,
    width: int = 540,
    height: int = 1200,
) -> tuple[int, int]:
    """Return the horizontal pixel span [x0, x1) of a lane at image row y."""
    if LANE_GEOMETRY == "legacy":
        return _lane_x_bounds_legacy(lane_idx, y_mid, camera_lane_offset, width, height)
    spacing = max(0.04 * width, _LANE_SPACING_PER_ROW * (y_mid - _VANISH_Y * height))
    cx = _VANISH_X * width + (float(lane_idx - 1) - _CAMERA_FOLLOW * camera_lane_offset) * spacing
    half = _CELL_HALF_WIDTH * spacing
    x0 = max(0, min(width - 2, int(round(cx - half))))
    x1 = max(x0 + 1, min(width, int(round(cx + half))))
    return x0, x1


def _lane_x_bounds_legacy(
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


_RAMP_SCAN_TOP_Y = 300
_RAMP_SCAN_BAND_PX = 26
_RAMP_MIN_PLANK_PX = 16
_RAMP_MIN_SKIRT_PX = 8
_RAMP_MAX_GAP_PX = 10
_RAMP_TRAIN_SCALE = 0.10


def _ramp_extent(
    rgb: np.ndarray,
    lane_idx: int,
    cam_offset: float,
    *,
    own_lane: bool,
) -> tuple[int, int] | None:
    """Return the y span (540x1200 rows) of a run-up ramp in a lane, or None.

    A ramp is safe to run into. Its plank is one flat violet with green near zero
    (measured RGB about (77, 0, 105)); train bodies measure green >= 13. Two cues must
    agree: a plank run in the lane centre, plus either the pleated dark-red skirt
    directly below it (ramp ahead) or, in the runner's own lane only, plank under the
    near bands (the runner is on the ramp or on a wagon roof).
    """
    h, w, _ = rgb.shape
    scale = h / 1200.0
    y_start = int(round(_RAMP_SCAN_TOP_Y * scale))
    y_end = int(round(_DEPTH_BANDS_540x1200[0][1] * scale))
    plank_parts: list[np.ndarray] = []
    skirt_parts: list[np.ndarray] = []
    band = max(2, int(round(_RAMP_SCAN_BAND_PX * scale)))
    for y0 in range(y_start, y_end, band):
        y1 = min(y_end, y0 + band)
        x0, x1 = _lane_x_bounds(lane_idx, 0.5 * (y0 + y1), cam_offset, width=w, height=h)
        quarter = (x1 - x0) // 4
        strip = rgb[y0:y1, x0 + quarter : max(x0 + quarter + 1, x1 - quarter)].astype(np.int16)
        r, g, b = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
        flat = g <= 10
        plank_parts.append(((r >= 58) & (r <= 98) & flat & (b >= 84) & (b <= 128)).mean(axis=1))
        skirt_parts.append(((r >= 55) & (r <= 112) & flat & (b >= 22) & (b <= 52)).mean(axis=1))
    plank = np.concatenate(plank_parts) >= 0.55
    skirt = np.concatenate(skirt_parts) >= 0.55
    min_plank = max(2, int(round(_RAMP_MIN_PLANK_PX * scale)))
    if int(plank.sum()) < min_plank:
        return None

    # Lowest plank run that is long enough.
    edges = np.flatnonzero(np.diff(np.concatenate(([False], plank, [False])).astype(np.int8)))
    runs = [(int(a), int(b)) for a, b in zip(edges[0::2], edges[1::2]) if b - a >= min_plank]
    if not runs:
        return None
    top, bottom = runs[-1]

    below = skirt[bottom : bottom + int(round((_RAMP_MAX_GAP_PX + 3 * _RAMP_MIN_SKIRT_PX) * scale))]
    skirt_rows = np.flatnonzero(below)
    if (
        skirt_rows.size >= max(2, int(round(_RAMP_MIN_SKIRT_PX * scale)))
        and skirt_rows[0] <= int(round(_RAMP_MAX_GAP_PX * scale))
    ):
        skirt_tail = skirt[bottom:]
        stop = np.flatnonzero(~skirt_tail[skirt_rows[0] :])
        skirt_end = bottom + skirt_rows[0] + (int(stop[0]) if stop.size else skirt_tail.size - skirt_rows[0])
        return y_start + top, y_start + skirt_end

    if own_lane:
        near_top = int(round(_DEPTH_BANDS_540x1200[2][0] * scale)) - y_start
        if float(plank[near_top:].mean()) >= 0.60:
            return y_start + top, y_end
    return None


_BARRIER_SCAN_TOP_Y = 400
_BARRIER_SCAN_BOTTOM_Y = 692
_BARRIER_MIN_BAR_PX = 6
_BARRIER_JOIN_GAP_PX = 14


def _barrier_in_lane(rgb: np.ndarray, lane_idx: int, cam_offset: float) -> tuple[int, int, bool] | None:
    """Return (top row, bottom row, must_jump) in 1200-row units for the nearest barrier in a lane.

    The striped bar faces the runner in shadow: measured dark red about (140, 3, 10) next to
    lavender about (158, 134, 166), not white. A bar with the bright chevron panel directly
    below it is a solid low barrier: jump. A bar with open space below it: roll under.
    """
    h, w, _ = rgb.shape
    scale = h / 1200.0
    y_start = int(round(_BARRIER_SCAN_TOP_Y * scale))
    y_end = int(round(_BARRIER_SCAN_BOTTOM_Y * scale))
    band = max(2, int(round(_RAMP_SCAN_BAND_PX * scale)))
    bar_parts: list[np.ndarray] = []
    panel_parts: list[np.ndarray] = []
    for y0 in range(y_start, y_end, band):
        y1 = min(y_end, y0 + band)
        x0, x1 = _lane_x_bounds(lane_idx, 0.5 * (y0 + y1), cam_offset, width=w, height=h)
        margin = (x1 - x0) // 3  # the side-lane columns sit up to a third of a lane off the track
        strip = rgb[y0:y1, max(0, x0 - margin) : min(w, x1 + margin)].astype(np.int16)
        r, g, b = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
        red = ((r >= 115) & (g <= 45) & (b <= 55) & (r - g >= 90)).mean(axis=1)
        lavender = (
            (r >= 140) & (r <= 190) & (g >= 115) & (g <= 155) & (b >= 145) & (b <= 190) & (r - g >= 12)
        ).mean(axis=1)
        white = ((r >= 190) & (g >= 185) & (b >= 205)).mean(axis=1)
        bar_parts.append((red >= 0.18) & (lavender >= 0.10))
        panel_parts.append((red >= 0.12) & (white >= 0.18))
    panel = np.concatenate(panel_parts)
    striped = np.concatenate(bar_parts) | panel
    min_bar = max(2, int(round(_BARRIER_MIN_BAR_PX * scale)))
    if int(striped.sum()) < min_bar:
        return None
    # Join the bar and its panel across the few plain rows between them.
    gap = max(1, int(round(_BARRIER_JOIN_GAP_PX * scale)))
    rows = np.flatnonzero(striped)
    breaks = np.flatnonzero(np.diff(rows) > gap)
    starts = np.concatenate(([0], breaks + 1))
    stops = np.concatenate((breaks, [rows.size - 1]))
    runs = [(int(rows[i]), int(rows[j]) + 1) for i, j in zip(starts, stops) if rows[j] - rows[i] + 1 >= min_bar]
    if not runs:
        return None
    top, bottom = runs[-1]
    # The part nearest the ground decides: chevron panel means a solid low barrier (jump);
    # a bare bar on posts means open space below it (roll). A coin can hide part of a panel.
    lowest_third = panel[bottom - max(min_bar, (bottom - top) // 3) : bottom]
    must_jump = float(lowest_third.mean()) >= 0.3
    return int(round((y_start + top) / scale)), int(round((y_start + bottom) / scale)), bool(must_jump)


def _solid_behind_bar(rgb: np.ndarray, lane_idx: int, cam_offset: float, top: int, bottom: int) -> bool:
    """True when a wall or wagon stands directly behind a bare bar (rows in 1200-row units).

    A roll passes the bar and then hits the object, so the lane is blocked. The strip just
    above the bar shows what is behind it: track floor when the lane is open, pale chevron
    stripes when it is the roll-under panel, and one solid dark colour for a wall or wagon.
    """
    h, w, _ = rgb.shape
    scale = h / 1200.0
    if top <= _BARRIER_SCAN_TOP_Y + 10 or bottom - top < 20:
        return False
    strip_h = max(14, int(0.9 * (bottom - top)))
    y0 = int(round(max(_RAMP_SCAN_TOP_Y, top - strip_h) * scale))
    y1 = int(round(top * scale))
    if y1 - y0 < 4:
        return False
    x0, x1 = _lane_x_bounds(lane_idx, 0.5 * (y0 + y1), cam_offset, width=w, height=h)
    inset = (x1 - x0) // 5
    patch = rgb[y0:y1, x0 + inset : max(x0 + inset + 1, x1 - inset)].astype(np.int16)
    r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    mx = np.maximum(np.maximum(r, g), b)
    sat = mx - np.minimum(np.minimum(r, g), b)
    floor = ((r >= 68) & (r <= 165) & (g >= 45) & (g <= 145) & (b >= 78) & (b <= 180) & (sat <= 72) & (b + 15 >= r)).mean()
    solid = (
        ((r > 70) & (g < 60) & (b < 75) & (r > g + 35))
        | ((sat > 72) & (b > 112) & (g < 98))
        | (mx < 64)
        | ((r > 195) & (g > 165) & (b < 115))
    ).mean()
    pale = ((r >= 140) & (g >= 115) & (b >= 145)).mean()
    return bool(floor < 0.15 and solid >= 0.55 and pale < 0.12)


_ROOF_ROWS = (860, 930)  # canvas rows at the runner's feet


def _roof_cover(rgb: np.ndarray, lane_idx: int, cam_offset: float, rows: tuple[int, int]) -> tuple[float, float, float]:
    """Return (roof colour, locomotive colour, track-floor colour) fractions in one lane band."""
    h, w, _ = rgb.shape
    y0, y1 = (int(round(v * h / 1200.0)) for v in rows)
    x0, x1 = _lane_x_bounds(lane_idx, 0.5 * (y0 + y1), cam_offset, width=w, height=h)
    patch = rgb[y0:y1, x0:x1].astype(np.int16)
    r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    wagon = ((r >= 50) & (r <= 135) & (g <= 35) & (b >= 15) & (b <= 75)).mean()
    plank = ((r >= 55) & (r <= 100) & (g <= 12) & (b >= 80) & (b <= 130)).mean()
    locomotive = (
        ((r >= 100) & (r <= 140) & (g >= 55) & (g <= 90) & (b >= 130) & (b <= 185) & (b >= r + 18))
        | ((r > 195) & (g > 165) & (b < 115))
    ).mean()
    mx = np.maximum(np.maximum(r, g), b)
    sat = mx - np.minimum(np.minimum(r, g), b)
    floor = (
        (r >= 68) & (r <= 165) & (g >= 45) & (g <= 145) & (b >= 78) & (b <= 180) & (sat <= 72) & (b + 15 >= r)
    ).mean()
    return float(wagon + plank), float(locomotive), float(floor)


def runner_on_roof(rgb: np.ndarray, lane_idx: int, cam_offset: float) -> bool:
    """True when the surface at the runner's feet is a ramp plank or a train roof.

    Measured on live frames (median RGB of the feet area): track bed (104, 67, 121), ramp
    plank (72, 1, 97), wagon roof (79, 6, 38), locomotive roof (117, 70, 160) with a yellow
    front (226, 196, 82). One of the roof colours must cover at least half of the area.
    """
    roof, locomotive, _ = _roof_cover(reference_canvas(rgb), lane_idx, cam_offset, _ROOF_ROWS)
    return bool(roof >= 0.5 or locomotive >= 0.5)


def roof_gap_depth(rgb: np.ndarray, lane_idx: int, cam_offset: float) -> int | None:
    """Return the nearest depth (0..2) where an elevated route has a gap, else None.

    On real roof sequences the gap cell has little roof colour and much track floor. A jump
    at that point clears the gap; staying on the roof only works while the roof continues.
    """
    for depth, rows in enumerate(_DEPTH_BANDS_540x1200[:3]):
        roof, locomotive, floor = _roof_cover(reference_canvas(rgb), lane_idx, cam_offset, rows)
        if roof + locomotive < 0.20 and floor >= 0.35:
            return depth
    return None


def station_lane_candidates(rgb: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Return clean station-lane planes as (side, left, top, right, bottom), nearest first.

    Las Vegas station lanes are clean magenta planes (measured median about (167, 40, 74))
    with a pale edge. Dark-red wagons are excluded by the brighter red and blue channels.
    `side` is -1 for the left outer route and +1 for the right outer route.
    """
    canvas = reference_canvas(rgb).astype(np.int16)
    r, g, b = canvas[:, :, 0], canvas[:, :, 1], canvas[:, :, 2]
    mask = ((r > 145) & (r < 215) & (g >= 15) & (g < 75) & (b > 45) & (b < 115) & (r - g > 70) & (b - g > 15)).astype(np.uint8)
    mask[:300] = 0
    mask[760:] = 0
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    candidates: list[tuple[int, int, int, int, int]] = []
    for label in range(1, count):
        left, top, width, height, area = (int(value) for value in stats[label])
        if area < 300 or width < 30 or not 8 <= height <= 80 or width / height < 1.2:
            continue
        patch = canvas[top : top + height, left : left + width]
        median = np.median(patch.reshape(-1, 3), axis=0)
        if not (145 <= median[0] <= 210 and median[1] <= 75 and 40 <= median[2] <= 115):
            continue
        side = -1 if left + width / 2 < canvas.shape[1] / 2 else 1
        candidates.append((side, left, top, left + width, top + height))
    candidates.sort(key=lambda item: item[4], reverse=True)
    return candidates


def runner_on_station(rgb: np.ndarray, lane_idx: int, cam_offset: float) -> bool:
    """True when a clean station-lane colour covers at least a third of the runner's feet."""
    canvas = reference_canvas(rgb).astype(np.int16)
    h, w, _ = canvas.shape
    y0, y1 = (int(round(v * h / 1200.0)) for v in _ROOF_ROWS)
    x0, x1 = _lane_x_bounds(lane_idx, 0.5 * (y0 + y1), cam_offset, width=w, height=h)
    patch = canvas[y0:y1, x0:x1]
    r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    station = (r > 145) & (r < 215) & (g >= 15) & (g < 75) & (b > 45) & (b < 115) & (r - g > 70) & (b - g > 15)
    return bool(station.mean() >= 0.33)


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
    rgb = reference_canvas(rgb)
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
            grid[lane_idx, d_idx, 3] = float(np.clip(coin_frac * 5.0, 0.0, 1.0))

    # Channels 1 and 2 mean "jump this" and "roll under this" for the nearest bar in the lane.
    for lane_idx in range(NUM_LANES):
        barrier = _barrier_in_lane(rgb, lane_idx, cam_offset)
        if barrier is None or barrier[1] <= _DEPTH_BANDS_540x1200[-1][0]:
            continue
        bar_top, bar_bottom, must_jump = barrier
        d_bar = next(d for d, (band_top, _) in enumerate(_DEPTH_BANDS_540x1200) if bar_bottom > band_top)
        if not must_jump and _solid_behind_bar(rgb, lane_idx, cam_offset, bar_top, bar_bottom):
            grid[lane_idx, d_bar:, 0] = 1.0  # blocked lane: the only safe action is a lane change
            continue
        grid[lane_idx, d_bar, 1 if must_jump else 2] = 1.0
        # The bar, its posts and its panel are dark red and would also read as a train.
        grid[lane_idx, max(0, d_bar - 2) : d_bar + 1, 0] *= 0.20

    ramp_extents: list[tuple[int, int] | None] = [None] * NUM_LANES
    for lane_idx in range(NUM_LANES):
        extent = _ramp_extent(rgb, lane_idx, cam_offset, own_lane=lane_idx == proj_lane)
        if extent is None:
            continue
        ramp_extents[lane_idx] = (int(extent[0] * 1200 / h), int(extent[1] * 1200 / h))
        for d_idx, (ry0, ry1) in enumerate(_DEPTH_BANDS_540x1200):
            band_mid = 0.5 * (ry0 + ry1) * h / 1200.0
            if extent[0] <= band_mid <= extent[1]:
                grid[lane_idx, d_idx, 0] *= _RAMP_TRAIN_SCALE

    return LaneFeatureSummary(
        lane_probs=lane_probs,
        estimated_lane=est_lane,
        visual_confident=visual_conf,
        guard_close=guard_close,
        grid=grid,
        on_roof=runner_on_roof(rgb, proj_lane, cam_offset),
        ramp_extents=tuple(ramp_extents),
        roof_gap_depth=roof_gap_depth(rgb, proj_lane, cam_offset) if runner_on_roof(rgb, proj_lane, cam_offset) else None,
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
