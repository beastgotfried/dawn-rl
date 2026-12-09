"""Debug picture of what the agent perceives: the lane grid as nodes and lines on the frame.

The picture goes to a file for the host dashboard. It is never drawn on the device screen,
because the agent reads that screen and the lines would change its input.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from .features import _DEPTH_BANDS_540x1200, LaneFeatureSummary, _lane_x_bounds, reference_canvas

TRAIN_THRESHOLD = 0.42
CROP_ROWS = (250, 1000)

_FREE = (60, 220, 120)
_TRAIN = (255, 70, 70)
_JUMP = (255, 215, 0)
_ROLL = (0, 220, 255)
_COIN = (255, 170, 0)
_OWN = (255, 255, 255)
_OTHER = (150, 160, 180)


def render_vision(
    rgb: np.ndarray,
    summary: LaneFeatureSummary,
    tracked_lane: int,
    *,
    model_input: np.ndarray | None = None,
) -> np.ndarray:
    """Return an RGB picture: one node per grid cell, one line per lane, own lane in white.

    Node colours: green open, red train, yellow J jump barrier, cyan R roll barrier;
    an orange ring marks coins. `model_input` (HxW or HxWx3) is the newest low-resolution
    frame that the network reads; it is pasted in the top-left corner.
    """
    rgb = reference_canvas(rgb)
    height, width, _ = rgb.shape
    scale = height / 1200.0
    canvas = rgb.copy()
    cam_offset = float(tracked_lane - 1)
    grid = summary.grid
    for lane in range(grid.shape[0]):
        points: list[tuple[int, int]] = []
        for depth, (band_top, band_bottom) in enumerate(_DEPTH_BANDS_540x1200):
            y_mid = 0.5 * (band_top + band_bottom) * scale
            x0, x1 = _lane_x_bounds(lane, y_mid, cam_offset, width=width, height=height)
            points.append(((x0 + x1) // 2, int(round(y_mid))))
        own = lane == tracked_lane
        cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, _OWN if own else _OTHER, 2 if own else 1, cv2.LINE_AA)
        for depth, (x, y) in enumerate(points):
            train, jump, roll, coin = (float(v) for v in grid[lane, depth])
            label = ""
            if jump >= 0.5:
                colour, label = _JUMP, "J"
            elif roll >= 0.5:
                colour, label = _ROLL, "R"
            elif train >= TRAIN_THRESHOLD:
                colour = _TRAIN
            else:
                colour = _FREE
            radius = 9 if label else 6
            cv2.circle(canvas, (x, y), radius, colour, -1, cv2.LINE_AA)
            cv2.circle(canvas, (x, y), radius, (10, 10, 20), 1, cv2.LINE_AA)
            if coin >= 0.25:
                cv2.circle(canvas, (x, y), radius + 4, _COIN, 2, cv2.LINE_AA)
            if label:
                cv2.putText(canvas, label, (x + 12, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)

    top = int(CROP_ROWS[0] * scale)
    bottom = int(CROP_ROWS[1] * scale)
    view = np.ascontiguousarray(canvas[top:bottom])
    lane_name = ("LEFT", "CENTER", "RIGHT")[max(0, min(2, int(tracked_lane)))]
    sure = "" if summary.visual_confident else " (lane not seen)"
    cv2.rectangle(view, (0, view.shape[0] - 26), (view.shape[1], view.shape[0]), (12, 16, 28), -1)
    cv2.putText(view, f"lane {lane_name}{sure}", (8, view.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 235, 245), 1, cv2.LINE_AA)
    if model_input is not None:
        inset = cv2.resize(model_input, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        h_in, w_in = inset.shape[:2]
        if h_in + 4 <= view.shape[0] and w_in + 4 <= view.shape[1]:
            view[2 : 2 + h_in, 2 : 2 + w_in] = inset if inset.ndim == 3 else inset[:, :, None]
            cv2.rectangle(view, (1, 1), (w_in + 2, h_in + 2), (230, 235, 245), 1)
    return view


def write_jpeg_atomic(path: str | Path, rgb: np.ndarray, *, quality: int = 72) -> None:
    """Write through a temporary file so a reader never gets a half-written picture."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed for the vision debug picture")
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_bytes(encoded.tobytes())
    os.replace(temporary, target)
