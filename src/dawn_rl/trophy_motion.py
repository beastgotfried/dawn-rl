"""Causal, conservative horizontal motion evidence for the Trophy Truck.

``TrophyMotion`` deliberately measures image motion rather than game distance.
It uses the accepted Trophy Truck pose as the vehicle anchor and a sparse,
masked background registration to remove camera pan and zoom.  The returned
number is signed visible-wheel-radii per second: rightward image motion is
positive and leftward image motion is negative.  A missing or ambiguous frame
breaks the chain and returns ``None``.

The estimator consumes 1200x540 RGB frames at the 10 Hz control cadence.
OpenCV is used when the optional fast dependency is present; without it the
estimator abstains rather than inventing motion.
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - exercised on minimal installations
    cv2 = None


_FRAME_SHAPE = (540, 1200, 3)
_DOWNSAMPLE = 2
_MIN_DT = 0.03
_MAX_DT = 0.35
_MAX_SPEED = 24.0
_MAX_VEHICLE_JUMP_RADII = 3.5


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and math.isfinite(float(value))


def _point(value: Any) -> np.ndarray | None:
    try:
        if len(value) != 2:
            return None
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return result if result.shape == (2,) and np.all(np.isfinite(result)) else None


def _pose_anchor(pose: Any) -> tuple[np.ndarray, float, tuple[float, float, float, float]] | None:
    """Return center, wheel radius, and a conservative truck mask rectangle."""
    if not isinstance(pose, dict) or pose.get("pose_accepted") is not True:
        return None
    wheels = pose.get("wheel_centers")
    if not isinstance(wheels, (list, tuple)) or not wheels:
        return None

    radii: list[float] = []
    for wheel in wheels:
        if not isinstance(wheel, dict):
            return None
        center = _point(wheel.get("center"))
        radius = wheel.get("radius_px")
        if center is None or not _finite_number(radius):
            return None
        radius = float(radius)
        if not 5.0 <= radius <= 100.0 or not (0.0 <= center[0] < 1200.0 and 0.0 <= center[1] < 540.0):
            return None
        # A tire claimed in a HUD strip is almost certainly a false pose.  The
        # supported Trophy Truck scene has ample margin around these bands.
        if center[1] < 28.0 or center[1] > 512.0:
            return None
        radii.append(radius)
    radius = float(np.median(radii))

    component = pose.get("body_component")
    if not isinstance(component, dict):
        return None
    # A wheel midpoint would jump when one wheel disappears. Always use the same body anchor.
    center = _point(component.get('center'))
    bbox = component.get('bbox')
    if (center is None or not isinstance(bbox, (list, tuple)) or len(bbox) != 4
            or not all(_finite_number(v) for v in bbox)):
        return None
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < center[0] < x1 <= 1200 and 0 <= y0 < center[1] < y1 <= 540):
        return None
    grow = max(2.5 * radius, 10.0)
    mask_box = (max(0.0, x0 - grow), max(0.0, y0 - grow),
                min(1200.0, x1 + grow), min(540.0, y1 + grow))
    return center, radius, mask_box


class TrophyMotion:
    """Estimate signed horizontal truck motion from consecutive RGB frames.

    A valid output is a rate in visible wheel radii per second.  The first
    accepted frame only primes temporal state.  Any invalid pose, discontinuous
    timestamp, insufficient background texture, or unreliable registration
    returns ``None`` and clears the chain so no stale interval is bridged.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._previous_gray: np.ndarray | None = None
        self._previous_center: np.ndarray | None = None
        self._previous_radius: float | None = None
        self._previous_mask_box: tuple[float, float, float, float] | None = None
        self._previous_timestamp: float | None = None
        self._velocity_history: deque[float] = deque(maxlen=3)

    @staticmethod
    def _gray(rgb: np.ndarray) -> np.ndarray | None:
        if cv2 is None:
            return None
        try:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            # Registration at half resolution is more than adequate for tire
            # sized motion and keeps the per-call cost small on 1200x540 input.
            return cv2.resize(gray, (600, 270), interpolation=cv2.INTER_AREA)
        except (cv2.error, ValueError, TypeError):
            return None

    @staticmethod
    def _scene_transform(previous: np.ndarray, current: np.ndarray,
                         mask_box: tuple[float, float, float, float] | None) -> np.ndarray | None:
        """Fit previous-scene -> current-scene scale/rotation/translation."""
        if cv2 is None:
            return None
        height, width = previous.shape
        mask = np.zeros((height, width), dtype=np.uint8)
        # Avoid common HUD bands.  They are allowed to animate independently
        # and must never explain apparent tire movement.
        mask[72:178, 40:width-16] = 255
        mask[178:height-10, 140:196] = 255
        mask[178:height-10, 426:495] = 255
        if mask_box is not None:
            x0, y0, x1, y1 = mask_box
            x0, x1 = int(np.floor(x0 / _DOWNSAMPLE)), int(np.ceil(x1 / _DOWNSAMPLE))
            y0, y1 = int(np.floor(y0 / _DOWNSAMPLE)), int(np.ceil(y1 / _DOWNSAMPLE))
            mask[max(0, y0):min(height, y1 + 1), max(0, x0):min(width, x1 + 1)] = 0
        try:
            points = cv2.goodFeaturesToTrack(previous, maxCorners=110, qualityLevel=.015,
                                             minDistance=7, blockSize=7, mask=mask)
        except cv2.error:
            return None
        if points is None or len(points) < 8:
            return None
        try:
            next_points, status, errors = cv2.calcOpticalFlowPyrLK(
                previous, current, points, None, winSize=(15, 15), maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, .02))
        except cv2.error:
            return None
        if next_points is None or status is None:
            return None
        keep = status.reshape(-1).astype(bool)
        if errors is not None:
            keep &= np.isfinite(errors.reshape(-1)) & (errors.reshape(-1) <= 35.0)
        old = points.reshape(-1, 2)[keep].astype(np.float32)
        new = next_points.reshape(-1, 2)[keep].astype(np.float32)
        if len(old) < 8:
            return None
        try:
            affine, inliers = cv2.estimateAffinePartial2D(
                old, new, method=cv2.RANSAC, ransacReprojThreshold=1.8,
                maxIters=100, confidence=.98, refineIters=10)
        except cv2.error:
            return None
        if affine is None or inliers is None:
            return None
        inlier = inliers.reshape(-1).astype(bool)
        if int(inlier.sum()) < 7 or float(inlier.mean()) < .58 or np.ptp(old[inlier, 0]) < 60:
            return None
        predicted = old @ affine[:, :2].T + affine[:, 2]
        residual = np.linalg.norm(predicted - new, axis=1)
        if float(np.median(residual[inlier])) > 1.35 or float(np.quantile(residual[inlier], .85)) > 2.5:
            return None
        scale = math.hypot(float(affine[0, 0]), float(affine[0, 1]))
        if not .78 <= scale <= 1.28:
            return None
        # Convert the half-resolution transform into full-frame coordinates.
        result = affine.astype(float)
        result[:, 2] *= _DOWNSAMPLE
        return result

    def update(self, rgb: Any, pose: Any, timestamp: Any) -> float | None:
        """Consume one frame and return signed horizontal radii/second evidence."""
        if (not isinstance(rgb, np.ndarray) or rgb.shape != _FRAME_SHAPE
                or rgb.dtype != np.uint8 or not isinstance(pose, dict)
                or not _finite_number(timestamp)):
            self.reset()
            return None
        anchor = _pose_anchor(pose)
        if anchor is None or cv2 is None:
            self.reset()
            return None
        center, radius, mask_box = anchor
        now = float(timestamp)
        gray = self._gray(rgb)
        if gray is None:
            self.reset()
            return None
        if self._previous_timestamp is None:
            self._previous_gray = gray
            self._previous_center = center
            self._previous_radius = radius
            self._previous_mask_box = mask_box
            self._previous_timestamp = now
            return None
        dt = now - self._previous_timestamp
        if not _MIN_DT <= dt <= _MAX_DT:
            self.reset()
            return None
        previous_center = self._previous_center
        previous_radius = self._previous_radius
        if previous_center is None or previous_radius is None:
            self.reset()
            return None
        if abs(radius / previous_radius - 1.0) > .42:
            self.reset()
            return None
        # Register only the scene.  Applying the affine to the previous truck
        # anchor removes camera translation, rotation, and uniform zoom.
        transform = self._scene_transform(self._previous_gray, gray, self._previous_mask_box)
        if transform is None:
            self.reset()
            return None
        expected = transform[:, :2] @ previous_center + transform[:, 2]
        delta_x = float(center[0] - expected[0])
        frame_radii = max(radius, previous_radius)
        if abs(delta_x) > _MAX_VEHICLE_JUMP_RADII * frame_radii:
            self.reset()
            return None
        speed = delta_x / (frame_radii * dt)
        if not math.isfinite(speed) or abs(speed) > _MAX_SPEED:
            self.reset()
            return None

        # A short median suppresses one bad feature fit while preserving a real
        # reversal immediately (mixed-sign windows use the newest observation).
        self._velocity_history.append(float(speed))
        if len(self._velocity_history) >= 3:
            values = tuple(self._velocity_history)
            if all(value >= 0.0 for value in values) or all(value <= 0.0 for value in values):
                speed = float(np.median(values))
        if abs(speed) < .04:
            speed = 0.0

        self._previous_gray = gray
        self._previous_center = center
        self._previous_radius = radius
        self._previous_mask_box = mask_box
        self._previous_timestamp = now
        return float(speed)
