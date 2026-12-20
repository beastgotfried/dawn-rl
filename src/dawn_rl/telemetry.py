"""Strictly causal driving telemetry features for HCR1 policies.

Every scalar feature is computed solely from confirmed past observations and
executed actions. No future frames, unaccepted estimates, or nonfinite values
can enter the vector. Features are bounded and paired with explicit validity
flags so missing OCR or pose readings never fabricate physical motion.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
import math
from typing import Any

import numpy as np

TELEMETRY_FEATURE_NAMES: tuple[str, ...] = (
    "pose_sin",
    "pose_cos",
    "angular_velocity",
    "angular_velocity_ema",
    "pose_valid",
    "fuel_fraction",
    "fuel_valid",
    "forward_speed",
    "forward_speed_ema",
    "distance_valid",
    "no_progress_seconds",
    "prev_action_coast",
    "prev_action_accelerate",
    "prev_action_brake",
    "recent_accel_fraction",
    "recent_brake_fraction",
)
TELEMETRY_DIM: int = len(TELEMETRY_FEATURE_NAMES)

TELEMETRY_V8_EXTRA_NAMES: tuple[str, ...] = (
    "airborne_flag",
    "min_wheel_clearance",
    "clearance_rate",
    "air_time_seconds",
    "terrain_slope_under",
    "terrain_slope_ahead",
    "pitch_vs_terrain_error",
    "ground_valid",
)
TELEMETRY_V8_FEATURE_NAMES: tuple[str, ...] = (*TELEMETRY_FEATURE_NAMES, *TELEMETRY_V8_EXTRA_NAMES)
TELEMETRY_V8_DIM: int = len(TELEMETRY_V8_FEATURE_NAMES)

TELEMETRY_V9_EXTRA_NAMES: tuple[str, ...] = (
    "front_wheel_clearance",
    "rear_wheel_clearance",
    "single_wheel_contact",
)
TELEMETRY_V9_FEATURE_NAMES: tuple[str, ...] = (*TELEMETRY_V8_FEATURE_NAMES, *TELEMETRY_V9_EXTRA_NAMES)
TELEMETRY_V9_DIM: int = len(TELEMETRY_V9_FEATURE_NAMES)
TELEMETRY_V10_FEATURE_NAMES = (
    *TELEMETRY_V9_FEATURE_NAMES,
    "front_wheel_valid", "rear_wheel_valid", "slope_under_valid", "slope_ahead_valid",
    "approach_speed", "approach_speed_valid", "held_action_seconds", "angular_velocity_valid",
    "landing_pitch_error", "landing_pitch_valid",
)
TELEMETRY_V10_DIM = len(TELEMETRY_V10_FEATURE_NAMES)
SUPPORTED_TELEMETRY_DIMS = (TELEMETRY_DIM, TELEMETRY_V8_DIM, TELEMETRY_V9_DIM, TELEMETRY_V10_DIM)


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def _clamp(value: float, low: float, high: float) -> float:
    return high if value > high else (low if value < low else value)


def _wrapped_delta_deg(current: float, previous: float) -> float:
    return (current - previous + 180.0) % 360.0 - 180.0


class DrivingTelemetryTracker:
    """Per-episode bounded causal telemetry state.

    Call ``reset(reset_info)`` at episode start and ``update(action, info)``
    after each accepted environment transition. ``vector()`` returns a freshly
    allocated float32 array of shape ``(dim,)``.
    """

    def __init__(self, *, action_window: int = 10, max_sample_gap_seconds: float = 0.5,
                 dim: int = TELEMETRY_DIM) -> None:
        if isinstance(action_window, bool) or not isinstance(action_window, int) or action_window < 1:
            raise ValueError("action_window must be a positive integer")
        if (isinstance(max_sample_gap_seconds, bool)
                or not isinstance(max_sample_gap_seconds, (int, float))
                or not math.isfinite(max_sample_gap_seconds)
                or max_sample_gap_seconds <= 0):
            raise ValueError("max_sample_gap_seconds must be finite and positive")
        if isinstance(dim, bool) or not isinstance(dim, int) or dim not in SUPPORTED_TELEMETRY_DIMS:
            raise ValueError(f"dim must be one of {SUPPORTED_TELEMETRY_DIMS}")
        self.action_window = action_window
        self.max_sample_gap_seconds = float(max_sample_gap_seconds)
        self.dim = dim
        self._actions: deque[int] = deque(maxlen=action_window)
        self.reset()

    def reset(self, info: Mapping[str, Any] | None = None) -> np.ndarray:
        """Reset all temporal accumulators for a new episode."""
        self._actions.clear()
        self._prev_action: int | None = None
        self._pose_sin = 0.0
        self._pose_cos = 1.0
        self._pose_valid = 0.0
        self._pose_dropout_ticks = 0
        self._last_angle: float | None = None
        self._last_angle_time: float | None = None
        self._ang_vel = 0.0
        self._ang_vel_ema = 0.0
        self._fuel = 1.0
        self._fuel_valid = 0.0
        self._last_distance: float | None = None
        self._last_distance_time: float | None = None
        self._max_distance: float | None = None
        self._max_distance_time: float | None = None
        self._speed = 0.0
        self._speed_ema = 0.0
        self._distance_valid = 0.0
        self._no_progress_s = 0.0
        self._airborne = 0.0
        self._min_clearance = 0.0
        self._clearance_rate = 0.0
        self._air_time = 0.0
        self._slope_under = 0.0
        self._slope_ahead = 0.0
        self._pitch_vs_terrain = 0.0
        self._ground_valid = 0.0
        self._ground_seen = False
        self._ground_dropout_ticks = 0
        self._last_ground_time: float | None = None
        self._front_clearance = 0.0
        self._rear_clearance = 0.0
        self._single_wheel_contact = 0.0
        self._motion: deque[tuple[float, float]] = deque(maxlen=32)
        self._last_frame_time: float | None = None
        self._held_seconds = 0.0
        self._trophy_features = (0.0,) * (TELEMETRY_V10_DIM - TELEMETRY_V9_DIM)
        if info is not None:
            self._ingest_measurements(info, initial=True)
        return self.vector()

    def _timestamp(self, info: Mapping[str, Any]) -> float | None:
        for key in ("outcome_observation_captured_at", "observation_captured_at"):
            value = _finite_number(info.get(key))
            if value is not None and value >= 0.0:
                return value
        return None

    def _ingest_measurements(self, info: Mapping[str, Any], *, initial: bool = False) -> None:
        timestamp = self._timestamp(info)

        trophy = self.dim == TELEMETRY_V10_DIM
        rate_valid = False
        angle = _finite_number(info.get("body_angle_deg"))
        if angle is not None and -180.0 <= angle <= 180.0:
            self._pose_dropout_ticks = 0
            radians = math.radians(angle)
            self._pose_sin = math.sin(radians)
            self._pose_cos = math.cos(radians)
            self._pose_valid = 1.0
            if (not initial and self._last_angle is not None
                    and self._last_angle_time is not None and timestamp is not None):
                dt = timestamp - self._last_angle_time
                if 0.0 < dt <= self.max_sample_gap_seconds:
                    raw_rate = _wrapped_delta_deg(angle, self._last_angle) / dt
                    rate_valid = abs(raw_rate) <= 360.0
                    self._ang_vel = _clamp(raw_rate / 180.0, -2.0, 2.0)
                    alpha = 1.0 - math.exp(-dt / 0.5)
                    self._ang_vel_ema = (1.0 - alpha) * self._ang_vel_ema + alpha * self._ang_vel
                else:
                    self._ang_vel = 0.0
            else:
                self._ang_vel = 0.0
            self._last_angle = angle
            self._last_angle_time = timestamp
        else:
            self._pose_dropout_ticks += 1
            pose_gap_ok = (
                timestamp is None
                or self._last_angle_time is None
                or (0.0 <= timestamp - self._last_angle_time <= self.max_sample_gap_seconds)
            )
            if not trophy and self._last_angle is not None and self._pose_dropout_ticks <= 3 and pose_gap_ok:
                self._ang_vel *= 0.5
                self._pose_valid = 1.0
            else:
                self._pose_valid = 0.0
                self._ang_vel = 0.0

        if trophy:
            if not self._pose_valid:
                self._pose_sin = self._pose_cos = 0.0
                self._last_angle = self._last_angle_time = None
            if not rate_valid:
                self._ang_vel = self._ang_vel_ema = 0.0

        fuel = _finite_number(info.get("fuel_fraction"))
        if fuel is not None and 0.0 <= fuel <= 1.0:
            self._fuel = fuel
            self._fuel_valid = 1.0
        else:
            self._fuel_valid = 0.0

        distance = _finite_number(info.get("distance_m"))
        deferred = info.get("reward_deferred") is True
        if trophy:
            if self._motion and (timestamp is None or not 0 < timestamp - self._motion[-1][0] <= self.max_sample_gap_seconds):
                self._motion.clear()
            if distance is None or deferred or timestamp is None:
                self._motion.clear()
            if not self._motion:
                self._last_distance = self._last_distance_time = None
                self._speed_ema = self._no_progress_s = 0.0
                self._max_distance_time = timestamp
            if distance is not None and not deferred and timestamp is not None:
                self._motion.append((timestamp, distance))
                while timestamp - self._motion[0][0] > 0.5:
                    self._motion.popleft()
        if distance is not None and not deferred:
            self._distance_valid = 1.0
            if (not initial and self._last_distance is not None
                    and self._last_distance_time is not None and timestamp is not None):
                dt = timestamp - self._last_distance_time
                if 0.0 < dt <= 4.0:
                    raw_speed = (distance - self._last_distance) / dt
                    self._speed = _clamp(raw_speed / 20.0, -1.0, 2.0)
                    alpha = 1.0 - math.exp(-dt / 1.0)
                    self._speed_ema = (1.0 - alpha) * self._speed_ema + alpha * self._speed
                else:
                    self._speed = 0.0
            else:
                self._speed = 0.0
            self._last_distance = distance
            self._last_distance_time = timestamp
            if self._max_distance is None or distance > self._max_distance:
                self._max_distance = distance
                self._max_distance_time = timestamp
                self._no_progress_s = 0.0
            elif self._max_distance_time is not None and timestamp is not None:
                self._no_progress_s = max(0.0, timestamp - self._max_distance_time)
        else:
            self._distance_valid = 0.0
            self._speed = 0.0
            if self._max_distance_time is not None and timestamp is not None:
                self._no_progress_s = max(0.0, timestamp - self._max_distance_time)

        if info.get("ground_valid") is True and (not trophy or self._pose_valid):
            self._ground_seen = True
            self._ground_dropout_ticks = 0
            self._last_ground_time = timestamp
            self._ground_valid = 1.0
            self._airborne = 1.0 if info.get("airborne") is True else 0.0
            min_clr = _finite_number(info.get("min_wheel_clearance_radii"))
            min_clr = 0.0 if (min_clr is not None and min_clr < -0.5) else min_clr
            self._min_clearance = _clamp(min_clr / 4.0, -0.5, 2.0) if min_clr is not None else 0.0
            clr_rate = _finite_number(info.get("clearance_rate_radii_s"))
            self._clearance_rate = _clamp(clr_rate / 10.0, -2.0, 2.0) if (not initial and clr_rate is not None) else 0.0
            air_t = _finite_number(info.get("air_time_seconds"))
            self._air_time = _clamp(air_t / 2.0, 0.0, 2.0) if air_t is not None else 0.0
            su = _finite_number(info.get("terrain_slope_under_deg"))
            self._slope_under = _clamp(su / 45.0, -1.5, 1.5) if su is not None else 0.0
            sa = _finite_number(info.get("terrain_slope_ahead_deg"))
            self._slope_ahead = _clamp(sa / 45.0, -1.5, 1.5) if sa is not None else 0.0
            pe = _finite_number(info.get("pitch_vs_terrain_deg"))
            self._pitch_vs_terrain = _clamp(pe / 45.0, -2.0, 2.0) if pe is not None else 0.0
            front_clr = _finite_number(info.get("front_clearance_radii"))
            front_clr = 0.0 if (front_clr is not None and front_clr < -0.5) else front_clr
            self._front_clearance = _clamp(front_clr / 4.0, -0.5, 2.0) if front_clr is not None else 0.0
            rear_clr = _finite_number(info.get("rear_clearance_radii"))
            rear_clr = 0.0 if (rear_clr is not None and rear_clr < -0.5) else rear_clr
            self._rear_clearance = _clamp(rear_clr / 4.0, -0.5, 2.0) if rear_clr is not None else 0.0
            self._single_wheel_contact = 1.0 if info.get("single_wheel_contact") is True else 0.0
        else:
            self._ground_dropout_ticks += 1
            ground_gap_ok = (
                timestamp is None
                or self._last_ground_time is None
                or (0.0 <= timestamp - self._last_ground_time <= self.max_sample_gap_seconds)
            )
            if not trophy and self._ground_seen and self._ground_dropout_ticks <= 3 and ground_gap_ok:
                self._clearance_rate *= 0.5
                self._ground_valid = 1.0
            else:
                self._ground_valid = 0.0
                self._airborne = 0.0
                self._min_clearance = 0.0
                self._clearance_rate = 0.0
                self._air_time = 0.0
                self._slope_under = 0.0
                self._slope_ahead = 0.0
                self._pitch_vs_terrain = 0.0
                self._front_clearance = 0.0
                self._rear_clearance = 0.0
                self._single_wheel_contact = 0.0

        if trophy:
            self._last_frame_time = timestamp
            self._trophy_features = self._trophy_measurements(info, rate_valid)

    def _trophy_measurements(self, info, rate_valid):
        front = _finite_number(info.get('front_clearance_radii'))
        rear = _finite_number(info.get('rear_clearance_radii'))
        front_valid = bool(self._ground_valid and front is not None and front >= -0.5)
        rear_valid = bool(self._ground_valid and rear is not None and rear >= -0.5)
        under_valid = bool(self._ground_valid and _finite_number(info.get('terrain_slope_under_deg')) is not None)
        ahead = _finite_number(info.get('terrain_slope_ahead_deg'))
        ahead_valid = bool(self._ground_valid and ahead is not None)
        if not (front_valid and rear_valid):
            self._airborne = self._single_wheel_contact = self._air_time = 0.0
        if not (under_valid or ahead_valid):
            self._pitch_vs_terrain = 0.0

        speed = 0.0
        if len(self._motion) >= 2:
            start, end = self._motion[0], self._motion[-1]
            speed = _clamp((end[1] - start[1]) / (end[0] - start[0]) / 20.0, -1.0, 2.0)

        # First-order projection only during measured descent, not a simulator prediction.
        error = None
        rate = _finite_number(info.get('clearance_rate_radii_s'))
        height = _finite_number(info.get('min_wheel_clearance_radii'))
        if (self._airborne and rate_valid and ahead_valid and rate is not None and rate < -0.5
                and height is not None and height > 0):
            seconds = height / -rate
            if seconds <= 0.5:
                projected = self._last_angle + self._ang_vel * 180.0 * seconds
                error = _clamp(_wrapped_delta_deg(projected, ahead) / 45.0, -2.0, 2.0)
        return (front_valid, rear_valid, under_valid, ahead_valid, speed, len(self._motion) >= 2,
                min(self._held_seconds / 2.0, 2.0), rate_valid, error or 0.0, error is not None)

    def update(self, action: int, info: Mapping[str, Any]) -> np.ndarray:
        """Record the executed action and its resulting observation metadata."""
        if isinstance(action, bool) or not isinstance(action, int) or action not in (0, 1, 2):
            raise ValueError("action must be 0, 1, or 2")
        if self.dim == TELEMETRY_V10_DIM:
            now = self._timestamp(info)
            dt = now - self._last_frame_time if now is not None and self._last_frame_time is not None else 0.0
            if 0 < dt <= self.max_sample_gap_seconds:
                self._held_seconds = (self._held_seconds if self._prev_action == action else 0.0) + dt
            else:
                self._held_seconds = 0.0
        self._prev_action = action
        self._actions.append(action)
        self._ingest_measurements(info, initial=False)
        return self.vector()

    def vector(self) -> np.ndarray:
        """Return a fresh finite float32 vector of shape ``(dim,)``."""
        count = len(self._actions)
        accel_frac = sum(1 for a in self._actions if a == 1) / count if count else 0.0
        brake_frac = sum(1 for a in self._actions if a == 2) / count if count else 0.0
        base_values = (
            self._pose_sin,
            self._pose_cos,
            self._ang_vel,
            self._ang_vel_ema,
            self._pose_valid,
            self._fuel if self._fuel_valid > 0.5 else 0.0,
            self._fuel_valid,
            self._speed,
            self._speed_ema,
            self._distance_valid,
            _clamp(self._no_progress_s / 5.0, 0.0, 2.0),
            1.0 if self._prev_action == 0 else 0.0,
            1.0 if self._prev_action == 1 else 0.0,
            1.0 if self._prev_action == 2 else 0.0,
            accel_frac,
            brake_frac,
        )
        if self.dim in (TELEMETRY_V9_DIM, TELEMETRY_V10_DIM):
            values = np.array((*base_values,
                               self._airborne,
                               self._min_clearance,
                               self._clearance_rate,
                               self._air_time,
                               self._slope_under,
                               self._slope_ahead,
                               self._pitch_vs_terrain,
                               self._ground_valid,
                               self._front_clearance,
                               self._rear_clearance,
                               self._single_wheel_contact, *self._trophy_features[:self.dim - TELEMETRY_V9_DIM]),
                              dtype=np.float32)
        elif self.dim == TELEMETRY_V8_DIM:
            values = np.array((*base_values,
                               self._airborne,
                               self._min_clearance,
                               self._clearance_rate,
                               self._air_time,
                               self._slope_under,
                               self._slope_ahead,
                               self._pitch_vs_terrain,
                               self._ground_valid), dtype=np.float32)
        else:
            values = np.array(base_values, dtype=np.float32)
        if not bool(np.isfinite(values).all()):
            raise ValueError("telemetry vector contains nonfinite values")
        return values


__all__ = [
    "SUPPORTED_TELEMETRY_DIMS",
    "TELEMETRY_DIM",
    "TELEMETRY_FEATURE_NAMES",
    "TELEMETRY_V8_DIM",
    "TELEMETRY_V8_EXTRA_NAMES",
    "TELEMETRY_V8_FEATURE_NAMES",
    "TELEMETRY_V9_DIM",
    "TELEMETRY_V9_EXTRA_NAMES",
    "TELEMETRY_V9_FEATURE_NAMES",
    "TELEMETRY_V10_DIM",
    "TELEMETRY_V10_FEATURE_NAMES",
    "DrivingTelemetryTracker",
]
