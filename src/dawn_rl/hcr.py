"""Gymnasium environments for the Hill Climb Racing 1 experiment.

The Android game is intentionally kept behind a small control seam.  This
module provides a deterministic vehicle model with the same action and
observation contract so that reward shaping, rollout storage, and policy
training can be tested before an emulator is connected.

The simulator is not intended to reproduce the game's physics.  It models the
signals that matter to a driving policy (progress, speed, pitch, fuel, and
contact) and makes the consequences of an action repeatable for a fixed seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Any, Iterable

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class HCRAction(IntEnum):
    """The compact control set used by the first HCR policy."""

    COAST = 0
    ACCELERATE = 1
    BRAKE_REVERSE = 2


@dataclass(frozen=True)
class HCRLevel:
    """Deterministic parameters for one simulated HCR1 stage."""

    level_id: str
    target_distance: float = 8.0
    max_steps: int = 600
    fuel_capacity: float = 1.0
    terrain_phase: float = 0.0
    terrain_amplitude: float = 0.12

    def __post_init__(self) -> None:
        if not self.level_id:
            raise ValueError("level_id must not be empty")
        if not math.isfinite(self.target_distance) or self.target_distance <= 0:
            raise ValueError("target_distance must be positive and finite")
        if (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, (int, np.integer))
            or self.max_steps <= 0
        ):
            raise ValueError("max_steps must be a positive integer")
        if not math.isfinite(self.fuel_capacity) or self.fuel_capacity <= 0:
            raise ValueError("fuel_capacity must be positive and finite")
        if not math.isfinite(self.terrain_phase):
            raise ValueError("terrain_phase must be finite")
        if not math.isfinite(self.terrain_amplitude) or self.terrain_amplitude < 0:
            raise ValueError("terrain_amplitude must be non-negative and finite")


def default_hcr_levels() -> tuple[HCRLevel, ...]:
    """Return small stages used by tests and local smoke training."""

    return (
        HCRLevel("countryside", target_distance=8.0, terrain_phase=0.0),
        HCRLevel(
            "desert",
            target_distance=10.0,
            terrain_phase=1.3,
            terrain_amplitude=0.16,
        ),
    )


class HillClimbEnv(gym.Env[dict[str, np.ndarray], int]):
    """A deterministic mock driving environment, not an Android backend.

    ``action_repeat`` counts synthetic integration ticks per policy step. It
    has no measured correspondence to Android frames or wall-clock time;
    device hold durations require separate calibration. State and rewards
    here exercise the interface only and cannot establish game performance.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        levels: Iterable[HCRLevel] | None = None,
        *,
        action_repeat: int = 4,
        frame_shape: tuple[int, int, int] = (84, 84, 3),
    ) -> None:
        super().__init__()
        self.levels = tuple(default_hcr_levels() if levels is None else levels)
        if not self.levels:
            raise ValueError("at least one level is required")
        if (
            isinstance(action_repeat, bool)
            or not isinstance(action_repeat, (int, np.integer))
            or action_repeat <= 0
        ):
            raise ValueError("action_repeat must be a positive integer")
        if len(frame_shape) != 3 or any(
            isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size <= 0
            for size in frame_shape
        ):
            raise ValueError("frame_shape must contain three positive integer dimensions")
        self.action_repeat = int(action_repeat)
        self.frame_shape = tuple(int(size) for size in frame_shape)

        # Telemetry is normalized to stable ranges so it can be consumed by a
        # small MLP while the frame branch is replaced by emulator screenshots.
        self.observation_space = spaces.Dict(
            {
                "telemetry": spaces.Box(
                    low=np.array([0.0, -1.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    high=np.ones(9, dtype=np.float32),
                    dtype=np.float32,
                ),
                "frame": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=self.frame_shape,
                    dtype=np.float32,
                ),
            }
        )
        self.action_space = spaces.Discrete(len(HCRAction))

        self.level: HCRLevel | None = None
        self.step_count = 0
        self.progress = 0.0
        self.speed = 0.0
        self.pitch = 0.0
        self.pitch_velocity = 0.0
        self.fuel = 0.0
        self.coins = 0
        self.wheel_contact = True
        self.crashed = False
        self._episode_done = False
        self.furthest_progress = 0.0
        self.previous_action = HCRAction.COAST

    def _select_level(self, options: dict[str, Any] | None) -> HCRLevel:
        options = options or {}
        requested = options.get("level_id")
        if requested is not None:
            for level in self.levels:
                if level.level_id == requested:
                    return level
            raise ValueError(f"unknown level_id: {requested}")
        return self.levels[int(self.np_random.integers(len(self.levels)))]

    def _terrain_slope(self) -> float:
        assert self.level is not None
        # Keep the terrain deterministic and bounded.  Progress is measured in
        # stage units, so the small frequency produces visible but manageable
        # hills in a short smoke rollout.
        phase = self.progress * 0.10 + self.level.terrain_phase
        return self.level.terrain_amplitude * (
            math.sin(phase) + 0.35 * math.sin(phase * 2.7)
        )

    def _advance_tick(self, action: HCRAction) -> None:
        assert self.level is not None
        slope = self._terrain_slope()
        throttle = {
            HCRAction.COAST: 0.0,
            HCRAction.ACCELERATE: 1.0,
            HCRAction.BRAKE_REVERSE: -0.70,
        }[action]
        if self.fuel <= 0.0:
            throttle = 0.0

        # A bounded toy model: throttle changes speed, terrain opposes motion,
        # and pitch follows terrain and acceleration.  It is deliberately
        # smooth so a learned policy receives a useful dense signal.
        self.speed += 0.075 * throttle - 0.018 * self.speed - 0.055 * slope
        self.speed = float(np.clip(self.speed, -0.70, 1.0))
        self.progress = max(0.0, self.progress + self.speed * 0.035)
        # A damped spring follows terrain without accumulating unbounded tilt
        # while standing still. These coefficients are synthetic, not fitted
        # to HCR1; mild default stages are reachable smoke-test fixtures.
        self.pitch_velocity = (
            0.86 * self.pitch_velocity + 0.018 * (slope - self.pitch) + 0.008 * throttle
        )
        self.pitch = float(np.clip(self.pitch + self.pitch_velocity, -1.0, 1.0))
        self.wheel_contact = abs(self.pitch) < 0.78

        # Fuel depletion follows elapsed synthetic integration ticks, including
        # coast and reverse. The amount is a mock fixture coefficient, not a
        # measured HCR1 consumption rate or a duration in real seconds.
        self.fuel = max(0.0, self.fuel - 0.0018)
        self.furthest_progress = max(self.furthest_progress, self.progress)
        # Revisiting a milestone after reversing cannot mint more coins.
        self.coins = int(self.furthest_progress // 1.0)

        # Extreme pitch at speed is the mock crash condition.
        if abs(self.pitch) >= 0.98 and abs(self.speed) > 0.45:
            self.crashed = True

    def _observation(self) -> dict[str, np.ndarray]:
        assert self.level is not None
        telemetry = np.array(
            [
                np.clip(self.progress / self.level.target_distance, 0.0, 1.0),
                np.clip(self.speed, -1.0, 1.0),
                np.clip(abs(self.pitch), 0.0, 1.0),
                np.clip(self.pitch, -1.0, 1.0),
                np.clip(self.pitch_velocity, -1.0, 1.0),
                np.clip(self.fuel / self.level.fuel_capacity, 0.0, 1.0),
                np.clip(self.coins / 20.0, 0.0, 1.0),
                float(self.wheel_contact),
                float(self.crashed),
            ],
            dtype=np.float32,
        )
        # The real backend replaces this placeholder with a downsampled screen
        # capture.  Keeping the key in the mock catches schema drift early.
        frame = np.zeros(self.frame_shape, dtype=np.float32)
        return {"telemetry": telemetry, "frame": frame}

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        self.level = self._select_level(options)
        self.step_count = 0
        self.progress = 0.0
        self.speed = 0.0
        self.pitch = 0.0
        self.pitch_velocity = 0.0
        self.fuel = self.level.fuel_capacity
        self.coins = 0
        self.wheel_contact = True
        self.crashed = False
        self._episode_done = False
        self.furthest_progress = 0.0
        self.previous_action = HCRAction.COAST
        return self._observation(), {"level_id": self.level.level_id}

    def step(
        self, action: int | np.integer | HCRAction
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self.level is None:
            raise RuntimeError("reset() must be called before step()")
        if self._episode_done:
            raise RuntimeError("cannot step a finished episode; call reset()")
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"HCR action must be an integer: {action!r}")
        action_value = int(action)
        if not self.action_space.contains(action_value):
            raise ValueError(f"invalid HCR action: {action_value}")
        selected = HCRAction(action_value)

        old_progress = self.progress
        ticks_executed = 0
        for _ in range(self.action_repeat):
            self._advance_tick(selected)
            ticks_executed += 1
            if self.crashed or self.progress >= self.level.target_distance or self.fuel <= 0.0:
                break
        self.step_count += 1
        self.previous_action = selected

        progress_delta = self.progress - old_progress
        # Signed displacement avoids rewarding repeated forward/backward
        # travel over the same patch, or positive speed without new progress.
        reward = 12.0 * progress_delta
        reached_goal = self.progress >= self.level.target_distance
        fuel_empty = self.fuel <= 0.0
        terminated = bool(reached_goal or self.crashed or fuel_empty)
        truncated = bool(self.step_count >= self.level.max_steps and not terminated)
        self._episode_done = terminated or truncated
        if reached_goal:
            reward += 10.0
        elif self.crashed:
            reward -= 5.0
        elif fuel_empty:
            reward -= 1.0
        elif truncated:
            reward -= 1.0

        info = {
            "level_id": self.level.level_id,
            "action": selected.name.lower(),
            "action_repeat": self.action_repeat,
            "ticks_executed": ticks_executed,
            "fuel_empty": fuel_empty,
            "progress": self.progress,
            "progress_delta": progress_delta,
            "speed": self.speed,
            "pitch": self.pitch,
            "fuel": self.fuel,
            "coins": self.coins,
            "crashed": self.crashed,
            "reached_goal": reached_goal,
        }
        return self._observation(), float(reward), terminated, truncated, info


class MockHillClimbEnv(HillClimbEnv):
    """Named mock environment for interface and training-loop smoke tests."""


__all__ = [
    "HCRAction",
    "HCRLevel",
    "HillClimbEnv",
    "MockHillClimbEnv",
    "default_hcr_levels",
]
