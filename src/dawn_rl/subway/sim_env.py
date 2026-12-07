"""Fast 3-lane Subway Surfers Gymnasium simulator for Option C sim-to-real pretraining.

Emits the exact same domain-invariant (frame_stack * 83,) float32 feature vector and
Discrete(5) action space as live Android SubwaySurfersEnv(obs_mode="features").
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .config import SubwayRewardConfig
from .env import ACTION_NAMES, SubwayAction
from .features import (
    CELL_CHANNELS,
    NUM_DEPTH_BINS,
    NUM_LANES,
    SINGLE_STEP_FEATURE_DIM,
    pack_feature_vector,
)

# Depth bin edges in world meters ahead of player (6 bins covering 0.0 -> 28.0 m)
_DEPTH_EDGES_M: tuple[float, ...] = (0.0, 3.2, 6.8, 11.0, 16.0, 21.8, 28.5)

# Obstacle types in sim
OBS_TRAIN = 0        # full-height solid train (must change lane)
OBS_LOW_BARRIER = 1  # jumpable barrier (JUMP or change lane)
OBS_HIGH_BARRIER = 2 # rollable barrier (ROLL or change lane)
OBS_COIN = 3         # collectible gold coin


@dataclass
class _SimObstacle:
    kind: int
    lane: int
    z_front: float   # nearest edge to player (m)
    z_back: float    # farthest edge from player (m)
    speed_mult: float = 1.0  # >1.0 for oncoming moving trains
    collected: bool = False


@dataclass(frozen=True)
class SubwaySimConfig:
    frame_stack: int = 3
    dt_seconds: float = 0.14
    base_speed_mps: float = 14.5
    max_speed_mps: float = 28.0
    speed_ramp_seconds: float = 140.0
    jump_duration_seconds: float = 0.56
    roll_duration_seconds: float = 0.56
    stumble_recovery_seconds: float = 5.0
    max_episode_seconds: float = 180.0
    domain_randomization: bool = True
    action_delay_prob: float = 0.08
    coin_bonus: float = 0.12
    action_cost: float = -0.02
    stumble_penalty: float = -1.5
    reward: SubwayRewardConfig = SubwayRewardConfig()


class SubwaySimEnv(gym.Env[np.ndarray, int]):
    """Fast 3-lane Subway Surfers simulator matching live Android feature observations."""

    metadata = {"render_modes": []}

    def __init__(self, config: SubwaySimConfig | None = None) -> None:
        super().__init__()
        self.config = config or SubwaySimConfig()
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.config.frame_stack * SINGLE_STEP_FEATURE_DIM,),
            dtype=np.float32,
        )

        self._lane: int = 1
        self._jump_timer: float = 0.0
        self._roll_timer: float = 0.0
        self._guard_timer: float = 0.0
        self._elapsed: float = 0.0
        self._steps: int = 0
        self._episode_return: float = 0.0
        self._coins_collected: int = 0
        self._prev_action: int = int(SubwayAction.NOOP)
        self._delayed_action: int | None = None
        self._obstacles: list[_SimObstacle] = []
        self._next_spawn_z: float = 12.0
        self._lateral_history: deque[tuple[int, int]] = deque(maxlen=8)
        self._frame_stack: deque[np.ndarray] = deque(maxlen=self.config.frame_stack)
        self._speed_scale: float = 1.0
        self._noise_scale: float = 1.0

    def _current_speed_mps(self) -> float:
        cfg = self.config
        frac = min(1.0, self._elapsed / max(cfg.speed_ramp_seconds, 1.0))
        return (cfg.base_speed_mps + (cfg.max_speed_mps - cfg.base_speed_mps) * frac) * self._speed_scale

    def _spawn_wave(self, z_start: float) -> float:
        """Spawn a solvable 3-lane obstacle pattern starting at z_start; return next spawn z."""
        rng = self.np_random
        pattern = int(rng.integers(0, 7))
        # Always guarantee at least 1 safe lane (or jump/roll escape) so every wave is 100% solvable.
        if pattern == 0:
            # 2 stationary trains blocking 2 lanes, 1 open lane with coins
            open_lane = int(rng.integers(0, 3))
            length = float(rng.uniform(7.5, 13.0))
            for lane in range(3):
                if lane != open_lane:
                    self._obstacles.append(_SimObstacle(OBS_TRAIN, lane, z_start, z_start + length, 1.0))
            for k in range(4):
                self._obstacles.append(_SimObstacle(OBS_COIN, open_lane, z_start + 1.5 * k, z_start + 1.5 * k + 0.8, 1.0))
            return z_start + length + float(rng.uniform(6.5, 11.0))

        if pattern == 1:
            # 1 oncoming fast train in 1 lane + stationary train in another, 1 guaranteed open lane
            lanes = rng.permutation(3)
            moving_lane, static_lane, open_lane = int(lanes[0]), int(lanes[1]), int(lanes[2])
            length = float(rng.uniform(6.5, 10.0))
            # Start oncoming train far enough ahead so it never overlaps a prior wave into a 3-lane wall
            self._obstacles.append(_SimObstacle(OBS_TRAIN, moving_lane, z_start + 8.0, z_start + 8.0 + length, 1.50))
            self._obstacles.append(_SimObstacle(OBS_TRAIN, static_lane, z_start, z_start + length, 1.0))
            for k in range(3):
                self._obstacles.append(_SimObstacle(OBS_COIN, open_lane, z_start + 2.0 * k, z_start + 2.0 * k + 0.8, 1.0))
            return z_start + length + float(rng.uniform(10.0, 14.0))

        if pattern == 2:
            # Single center/side train + low jump barrier in another lane + open lane
            lanes = rng.permutation(3)
            self._obstacles.append(_SimObstacle(OBS_TRAIN, int(lanes[0]), z_start, z_start + float(rng.uniform(7.0, 11.0)), 1.0))
            self._obstacles.append(_SimObstacle(OBS_LOW_BARRIER, int(lanes[1]), z_start + 1.0, z_start + 2.4, 1.0))
            self._obstacles.append(_SimObstacle(OBS_COIN, int(lanes[1]), z_start + 1.2, z_start + 2.2, 1.0))
            return z_start + float(rng.uniform(11.0, 16.0))

        if pattern == 3:
            # All 3 lanes have barriers (mix of low jump and high roll — teaches JUMP and ROLL directly!)
            for lane in range(3):
                kind = OBS_LOW_BARRIER if float(rng.random()) < 0.5 else OBS_HIGH_BARRIER
                self._obstacles.append(_SimObstacle(kind, lane, z_start, z_start + 1.6, 1.0))
            return z_start + float(rng.uniform(8.5, 12.5))

        if pattern == 4:
            # 2 trains flanking 1 lane with a low jump or high roll barrier in the corridor
            corridor = int(rng.integers(0, 3))
            length = float(rng.uniform(9.0, 14.0))
            for lane in range(3):
                if lane != corridor:
                    self._obstacles.append(_SimObstacle(OBS_TRAIN, lane, z_start, z_start + length, 1.0))
            bar_kind = OBS_LOW_BARRIER if float(rng.random()) < 0.5 else OBS_HIGH_BARRIER
            self._obstacles.append(_SimObstacle(bar_kind, corridor, z_start + 3.5, z_start + 5.0, 1.0))
            return z_start + length + float(rng.uniform(6.5, 10.5))

        if pattern == 5:
            # Single oncoming train in player's or random lane + coins in adjacent lane
            target = self._lane if float(rng.random()) < 0.6 else int(rng.integers(0, 3))
            length = float(rng.uniform(6.5, 10.0))
            self._obstacles.append(_SimObstacle(OBS_TRAIN, target, z_start + 7.0, z_start + 7.0 + length, 1.50))
            alt = (target + (1 if float(rng.random()) < 0.5 else 2)) % 3
            for k in range(3):
                self._obstacles.append(_SimObstacle(OBS_COIN, alt, z_start + 2.0 * k, z_start + 2.0 * k + 0.8, 1.0))
            return z_start + length + float(rng.uniform(9.5, 13.5))

        # pattern == 6: Staggered slalom (train in lane A, then train in lane B 7m later)
        lane_a = int(rng.integers(0, 3))
        lane_b = (lane_a + int(rng.integers(1, 3))) % 3
        self._obstacles.append(_SimObstacle(OBS_TRAIN, lane_a, z_start, z_start + 8.5, 1.0))
        self._obstacles.append(_SimObstacle(OBS_TRAIN, lane_b, z_start + 6.5, z_start + 15.0, 1.0))
        return z_start + float(rng.uniform(15.5, 20.0))

    def _fill_horizon(self) -> None:
        while self._next_spawn_z < 48.0:
            self._next_spawn_z = self._spawn_wave(self._next_spawn_z)

    def _render_features(self) -> np.ndarray:
        rng = self.np_random
        dr = self.config.domain_randomization
        grid = np.zeros((NUM_LANES, NUM_DEPTH_BINS, CELL_CHANNELS), dtype=np.float32)

        # Background baseline matching measured live extract_lane_grid() clear-track floor (~0.02..0.14)
        if dr:
            grid[:, :, 0] = rng.uniform(0.02, 0.14, size=(NUM_LANES, NUM_DEPTH_BINS)).astype(np.float32)

        for obs in self._obstacles:
            if obs.collected or obs.z_back < 0.0 or obs.z_front > _DEPTH_EDGES_M[-1]:
                continue
            for d in range(NUM_DEPTH_BINS):
                e0, e1 = _DEPTH_EDGES_M[d], _DEPTH_EDGES_M[d + 1]
                overlap = min(obs.z_back, e1) - max(obs.z_front, e0)
                if overlap <= 0.0:
                    continue
                fill = min(1.0, overlap / max(e1 - e0, 0.5))
                if obs.kind == OBS_TRAIN:
                    val = 0.50 + 0.45 * fill
                    if dr:
                        val *= float(rng.uniform(0.80, 1.12))
                    grid[obs.lane, d, 0] = max(grid[obs.lane, d, 0], float(np.clip(val, 0.0, 1.0)))
                elif obs.kind == OBS_LOW_BARRIER:
                    val = 0.55 + 0.40 * fill
                    if dr:
                        val *= float(rng.uniform(0.80, 1.10))
                    grid[obs.lane, d, 1] = max(grid[obs.lane, d, 1], float(np.clip(val, 0.0, 1.0)))
                    grid[obs.lane, d, 2] = max(grid[obs.lane, d, 2], float(np.clip(0.25 * val, 0.0, 1.0)))
                elif obs.kind == OBS_HIGH_BARRIER:
                    val = 0.55 + 0.40 * fill
                    if dr:
                        val *= float(rng.uniform(0.80, 1.10))
                    grid[obs.lane, d, 2] = max(grid[obs.lane, d, 2], float(np.clip(val, 0.0, 1.0)))
                    grid[obs.lane, d, 1] = max(grid[obs.lane, d, 1], float(np.clip(0.25 * val, 0.0, 1.0)))
                elif obs.kind == OBS_COIN:
                    val = 0.60 + 0.40 * fill
                    grid[obs.lane, d, 3] = max(grid[obs.lane, d, 3], float(np.clip(val, 0.0, 1.0)))

        # Sensor noise + occasional 5% single-cell flicker for sim-to-real robustness
        if dr:
            noise = rng.normal(0.0, 0.05 * self._noise_scale, size=grid.shape).astype(np.float32)
            grid = np.clip(grid + noise, 0.0, 1.0)

        # Soft lane probs matching live hoodie centroid softness (~0.80 peak, ~0.10 adjacent)
        if self._lane == 0:
            lp = (0.82, 0.14, 0.04) if dr else (1.0, 0.0, 0.0)
        elif self._lane == 1:
            lp = (0.11, 0.78, 0.11) if dr else (0.0, 1.0, 0.0)
        else:
            lp = (0.04, 0.14, 0.82) if dr else (0.0, 0.0, 1.0)

        return pack_feature_vector(
            lp,
            is_jumping=1.0 if self._jump_timer > 0.0 else 0.0,
            is_rolling=1.0 if self._roll_timer > 0.0 else 0.0,
            guard_close=1.0 if self._guard_timer > 0.0 else 0.0,
            grid=grid,
            prev_action=self._prev_action,
        )

    def _stacked_obs(self) -> np.ndarray:
        return np.concatenate(list(self._frame_stack), axis=0).astype(np.float32, copy=False)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._lane = 1
        self._jump_timer = 0.0
        self._roll_timer = 0.0
        self._guard_timer = 2.0  # matches live run start where guard trails behind for ~2s
        self._elapsed = 0.0
        self._steps = 0
        self._episode_return = 0.0
        self._coins_collected = 0
        self._prev_action = int(SubwayAction.NOOP)
        self._delayed_action = None
        self._obstacles = []
        self._next_spawn_z = float(self.np_random.uniform(10.0, 15.0))
        self._lateral_history.clear()
        if self.config.domain_randomization:
            self._speed_scale = float(self.np_random.uniform(0.88, 1.15))
            self._noise_scale = float(self.np_random.uniform(0.7, 1.3))
        else:
            self._speed_scale = 1.0
            self._noise_scale = 0.0

        self._fill_horizon()
        feat = self._render_features()
        self._frame_stack.clear()
        for _ in range(self.config.frame_stack):
            self._frame_stack.append(feat)
        return self._stacked_obs(), {"survival_seconds": 0.0, "coins": 0, "lane": self._lane}

    def _train_occupies(self, lane: int, z_lo: float, z_hi: float) -> bool:
        for obs in self._obstacles:
            if obs.kind == OBS_TRAIN and obs.lane == lane:
                if obs.z_front <= z_hi and obs.z_back >= z_lo:
                    return True
        return False

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = int(action)
        if not self.action_space.contains(act):
            raise ValueError(f"Action {act} outside action_space")
        cfg = self.config
        dt = cfg.dt_seconds

        # Optional 1-step action delay domain randomization
        exec_act = act
        if self._delayed_action is not None:
            exec_act = self._delayed_action
            self._delayed_action = None
        elif cfg.domain_randomization and act != SubwayAction.NOOP and float(self.np_random.random()) < cfg.action_delay_prob:
            self._delayed_action = act
            exec_act = int(SubwayAction.NOOP)

        stumbled = False
        if exec_act == SubwayAction.LEFT:
            target = self._lane - 1
            if target < 0 or self._train_occupies(target, -0.4, 1.2):
                stumbled = True
            else:
                self._lane = target
        elif exec_act == SubwayAction.RIGHT:
            target = self._lane + 1
            if target > 2 or self._train_occupies(target, -0.4, 1.2):
                stumbled = True
            else:
                self._lane = target
        elif exec_act == SubwayAction.JUMP:
            self._roll_timer = 0.0
            if self._jump_timer <= 0.0:
                self._jump_timer = cfg.jump_duration_seconds
        elif exec_act == SubwayAction.ROLL:
            # Mid-air roll immediately cancels jump (fast drop!) just like Subway Surfers
            self._jump_timer = 0.0
            self._roll_timer = cfg.roll_duration_seconds

        # Advance world along z
        speed = self._current_speed_mps()
        dz_base = speed * dt
        crashed = False
        crash_reason: str | None = None
        coins_step = 0

        for obs in self._obstacles:
            old_front = obs.z_front
            dz = dz_base * obs.speed_mult
            obs.z_front -= dz
            obs.z_back -= dz
            if obs.collected or obs.lane != self._lane:
                continue
            # Check swept intersection across player z in [0.0, 0.9]
            hit_front = (old_front > 0.0 and obs.z_front <= 0.9) or (obs.z_front <= 0.9 and obs.z_back >= 0.0)
            if not hit_front:
                continue
            if obs.kind == OBS_COIN:
                obs.collected = True
                coins_step += 1
            elif obs.kind == OBS_TRAIN:
                crashed = True
                crash_reason = "crash_train"
            elif obs.kind == OBS_LOW_BARRIER:
                if self._jump_timer <= 0.0:
                    crashed = True
                    crash_reason = "crash_low_barrier"
            elif obs.kind == OBS_HIGH_BARRIER:
                if self._roll_timer <= 0.0:
                    crashed = True
                    crash_reason = "crash_high_barrier"

        # Side stumble: first stumble brings guard close; second while guard is close = fatal catch
        stumble_pen = 0.0
        if stumbled and not crashed:
            if self._guard_timer > 0.0:
                crashed = True
                crash_reason = "crash_stumble_guard"
            else:
                self._guard_timer = cfg.stumble_recovery_seconds
                stumble_pen = cfg.stumble_penalty

        # Prune passed obstacles & spawn ahead
        self._obstacles = [o for o in self._obstacles if o.z_back > -3.0]
        self._next_spawn_z -= dz_base
        self._fill_horizon()

        # Timers & counters
        self._jump_timer = max(0.0, self._jump_timer - dt)
        self._roll_timer = max(0.0, self._roll_timer - dt)
        self._guard_timer = max(0.0, self._guard_timer - dt)
        self._elapsed += dt
        self._steps += 1
        self._coins_collected += coins_step
        self._prev_action = act

        # Anti-flapping double reversal check
        flapping_pen = 0.0
        if act in (SubwayAction.LEFT, SubwayAction.RIGHT):
            win = cfg.reward.flapping_window_steps
            recent = [a for s, a in self._lateral_history if (self._steps - s) <= win]
            self._lateral_history.append((self._steps, act))
            if len(recent) >= 2 and recent[-1] != act and recent[-2] == act:
                flapping_pen = float(cfg.reward.flapping_penalty)

        terminated = False
        truncated = False
        if crashed:
            terminated = True
            reward = float(cfg.reward.crash_penalty)
        else:
            alive = min(
                cfg.reward.alive_reward_cap,
                cfg.reward.alive_reward_base + cfg.reward.alive_reward_growth_per_step * self._steps,
            )
            act_cost = cfg.action_cost if act != SubwayAction.NOOP else 0.0
            reward = float(alive + coins_step * cfg.coin_bonus + act_cost + flapping_pen + stumble_pen)
            if self._elapsed >= cfg.max_episode_seconds:
                truncated = True
                crash_reason = "time_limit"

        self._episode_return += reward
        feat = self._render_features()
        self._frame_stack.append(feat)
        info = {
            "survival_seconds": self._elapsed,
            "episode_steps": self._steps,
            "episode_return": self._episode_return,
            "coins": self._coins_collected,
            "lane": self._lane,
            "action_name": ACTION_NAMES.get(act, str(act)),
            "termination_reason": crash_reason,
            "stumbled": stumbled,
        }
        return self._stacked_obs(), reward, terminated, truncated, info


def register_subway_sim_env(env_id: str = "DawnSubwaySurfersSim-v0") -> None:
    if env_id not in gym.envs.registry:
        gym.register(
            id=env_id,
            entry_point="dawn_rl.subway.sim_env:SubwaySimEnv",
        )
