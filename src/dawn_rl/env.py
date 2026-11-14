"""Gymnasium-compatible shot-level environment used before Android integration.

The mock environment deliberately exposes the same control contract we will use
for the real game: Astra proposes a shot and a small policy supplies residual
angle/power corrections plus an optional target override.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass(frozen=True)
class MockTarget:
    """A deterministic target in the mock physics world."""

    target_id: str
    x: float
    y: float
    ideal_angle_degrees: float
    ideal_power: float
    object_type: int = 1  # 1 = pig, 2 = support block, 3 = explosive
    material: int = 0
    priority: float = 1.0

    def __post_init__(self) -> None:
        if not self.target_id:
            raise ValueError("target_id must not be empty")
        if not 0.0 <= self.x <= 1.0 or not 0.0 <= self.y <= 1.0:
            raise ValueError("target coordinates must be in [0, 1]")
        if not 0.0 <= self.ideal_angle_degrees <= 90.0:
            raise ValueError("ideal_angle_degrees must be in [0, 90]")
        if not 0.0 <= self.ideal_power <= 1.0:
            raise ValueError("ideal_power must be in [0, 1]")
        if self.object_type not in (1, 2, 3):
            raise ValueError("object_type must be 1, 2, or 3")
        if self.material not in (0, 1, 2, 3):
            raise ValueError("material must be in [0, 3]")
        if not 0.0 <= self.priority <= 1.0:
            raise ValueError("priority must be in [0, 1]")


@dataclass(frozen=True)
class MockLevel:
    """A small deterministic level specification."""

    level_id: str
    targets: tuple[MockTarget, ...]
    max_shots: int = 5

    def __post_init__(self) -> None:
        if not self.level_id:
            raise ValueError("level_id must not be empty")
        if not self.targets:
            raise ValueError("a level must contain at least one target")
        if self.max_shots <= 0:
            raise ValueError("max_shots must be positive")


def default_levels() -> tuple[MockLevel, ...]:
    return (
        MockLevel(
            level_id="mock-001",
            targets=(
                MockTarget("pig-a", 0.72, 0.34, 42.0, 0.78, priority=1.0),
                MockTarget("pig-b", 0.86, 0.25, 36.0, 0.84, priority=0.8),
            ),
        ),
        MockLevel(
            level_id="mock-002",
            targets=(
                MockTarget("support-a", 0.63, 0.55, 48.0, 0.68, object_type=2, material=1),
                MockTarget("pig-c", 0.81, 0.29, 39.0, 0.82, priority=1.0),
            ),
        ),
    )


class MockAngryBirdsEnv(gym.Env[dict[str, np.ndarray], dict[str, Any]]):
    """A deterministic, shot-level environment for integration tests.

    It is intentionally not a physics simulator. It validates the interfaces,
    reward flow, episode bookkeeping, and residual-action contract before the
    real Android backend is connected.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        levels: Iterable[MockLevel] | None = None,
        *,
        max_objects: int = 8,
        angle_residual_degrees: float = 12.0,
        power_residual: float = 0.20,
        astra_angle_bias_degrees: float = 0.0,
        astra_power_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.levels = tuple(levels or default_levels())
        if not self.levels:
            raise ValueError("at least one level is required")
        if max_objects <= 0:
            raise ValueError("max_objects must be positive")
        if any(len(level.targets) > max_objects for level in self.levels):
            raise ValueError("max_objects must cover every level target")

        self.max_objects = max_objects
        self.angle_residual_degrees = float(angle_residual_degrees)
        self.power_residual = float(power_residual)
        self.astra_angle_bias_degrees = float(astra_angle_bias_degrees)
        self.astra_power_bias = float(astra_power_bias)
        if not math.isfinite(self.astra_angle_bias_degrees):
            raise ValueError("astra_angle_bias_degrees must be finite")
        if not math.isfinite(self.astra_power_bias):
            raise ValueError("astra_power_bias must be finite")

        # Scene rows are [type, x, y, width, height, alive, material, priority].
        self.observation_space = spaces.Dict(
            {
                "scene": spaces.Box(0.0, 1.0, shape=(max_objects, 8), dtype=np.float32),
                "current_bird": spaces.Discrete(4),
                "remaining_birds": spaces.Box(0.0, 5.0, shape=(1,), dtype=np.float32),
                "previous_outcome": spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32),
                # angle normalized to [0, 1], then power and confidence.
                "astra_proposal": spaces.Box(0.0, 1.0, shape=(3,), dtype=np.float32),
                "step_count": spaces.Box(
                    0.0,
                    float(max(level.max_shots for level in self.levels)),
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        )
        self.action_space = spaces.Dict(
            {
                "target_index": spaces.Discrete(max_objects),
                "delta_angle": spaces.Box(-1.0, 1.0, shape=(), dtype=np.float32),
                "delta_power": spaces.Box(-1.0, 1.0, shape=(), dtype=np.float32),
            }
        )

        self.level: MockLevel | None = None
        self.alive: list[bool] = []
        self.remaining_birds = 0
        self.step_count = 0
        self.previous_outcome = np.zeros(4, dtype=np.float32)
        self.astra_proposal = np.zeros(3, dtype=np.float32)

    def _select_level(self, options: dict[str, Any] | None) -> MockLevel:
        options = options or {}
        requested = options.get("level_id")
        if requested is not None:
            for level in self.levels:
                if level.level_id == requested:
                    return level
            raise ValueError(f"unknown level_id: {requested}")
        # ``super().reset(seed=...)`` initializes ``np_random`` before this
        # helper is called. Sampling through it keeps repeated seeded resets
        # deterministic, which is part of the Gymnasium environment contract.
        return self.levels[int(self.np_random.integers(len(self.levels)))]

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        # The mock only uses a practical 0–90 degree launch range.
        return float(np.clip(angle / 90.0, 0.0, 1.0))

    def _make_scene(self) -> np.ndarray:
        scene = np.zeros((self.max_objects, 8), dtype=np.float32)
        if self.level is None:
            return scene
        for index, target in enumerate(self.level.targets):
            scene[index] = np.array(
                [
                    target.object_type / 3.0,
                    target.x,
                    target.y,
                    0.06,
                    0.06,
                    float(self.alive[index]),
                    target.material / 3.0,
                    target.priority,
                ],
                dtype=np.float32,
            )
        return scene

    def _observation(self) -> dict[str, np.ndarray]:
        return {
            "scene": self._make_scene(),
            "current_bird": np.int64(min(3, max(0, self.step_count))),
            "remaining_birds": np.array([self.remaining_birds], dtype=np.float32),
            "previous_outcome": self.previous_outcome.copy(),
            "astra_proposal": self.astra_proposal.copy(),
            "step_count": np.array([self.step_count], dtype=np.float32),
        }

    def _proposal_for_first_alive_target(self) -> np.ndarray:
        if self.level is None:
            return np.zeros(3, dtype=np.float32)
        for target, alive in zip(self.level.targets, self.alive):
            if alive:
                angle = float(
                    np.clip(target.ideal_angle_degrees + self.astra_angle_bias_degrees, 0.0, 90.0)
                )
                power = float(np.clip(target.ideal_power + self.astra_power_bias, 0.0, 1.0))
                return np.array(
                    [
                        self._normalize_angle(angle),
                        power,
                        0.75,
                    ],
                    dtype=np.float32,
                )
        return np.zeros(3, dtype=np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        self.level = self._select_level(options)
        self.alive = [True] * len(self.level.targets)
        self.remaining_birds = min(5, self.level.max_shots)
        self.step_count = 0
        self.previous_outcome = np.zeros(4, dtype=np.float32)
        self.astra_proposal = self._proposal_for_first_alive_target()
        return self._observation(), {"level_id": self.level.level_id}

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self.level is None:
            raise RuntimeError("reset() must be called before step()")
        target_index = int(action.get("target_index", 0))
        target_index = int(np.clip(target_index, 0, self.max_objects - 1))
        delta_angle = float(np.asarray(action.get("delta_angle", 0.0)))
        delta_power = float(np.asarray(action.get("delta_power", 0.0)))
        delta_angle = float(np.clip(delta_angle, -1.0, 1.0))
        delta_power = float(np.clip(delta_power, -1.0, 1.0))

        valid_target = target_index < len(self.level.targets) and self.alive[target_index]
        if not valid_target:
            # Invalid target overrides are safe but receive no progress reward.
            target_index = next((i for i, value in enumerate(self.alive) if value), 0)

        target = self.level.targets[target_index]
        proposed_angle = float(self.astra_proposal[0]) * 90.0
        proposed_power = float(self.astra_proposal[1])
        final_angle = proposed_angle + delta_angle * self.angle_residual_degrees
        final_power = float(np.clip(proposed_power + delta_power * self.power_residual, 0.0, 1.0))

        angle_error = abs(final_angle - target.ideal_angle_degrees)
        power_error = abs(final_power - target.ideal_power)
        hit = bool(valid_target and angle_error <= 3.5 and power_error <= 0.07)

        self.step_count += 1
        self.remaining_birds -= 1
        if hit:
            self.alive[target_index] = False

        pigs_destroyed = int(hit and target.object_type == 1)
        reward = (1.0 if hit else -0.15) + (0.15 if pigs_destroyed else 0.0)
        all_destroyed = not any(self.alive)
        if all_destroyed:
            reward += 5.0
        elif self.remaining_birds <= 0 or self.step_count >= self.level.max_shots:
            reward -= 2.0

        terminated = all_destroyed or self.remaining_birds <= 0
        truncated = self.step_count >= self.level.max_shots and not all_destroyed
        self.previous_outcome = np.array(
            [float(hit), float(pigs_destroyed), float(angle_error / 90.0), float(power_error)],
            dtype=np.float32,
        )
        self.astra_proposal = self._proposal_for_first_alive_target()
        info = {
            "level_id": self.level.level_id,
            "target_id": target.target_id,
            "hit": hit,
            "pigs_destroyed": pigs_destroyed,
            "angle_degrees": final_angle,
            "power": final_power,
            "angle_error": angle_error,
            "power_error": power_error,
            "remaining_birds": self.remaining_birds,
        }
        return self._observation(), float(reward), terminated, truncated, info
