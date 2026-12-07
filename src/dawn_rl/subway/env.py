"""Gymnasium environment for Subway Surfers on Android."""
from __future__ import annotations

from collections import deque
from enum import IntEnum
import time
from typing import Any, Callable

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .backend import SubwayBackend, SubwayGrpcBackend
from .config import SubwayEnvConfig
from .features import extract_lane_grid, pack_feature_vector
from .vision import (
    ScreenReading,
    SubwayScreenDetector,
    SubwayScreenState,
    compute_frame_motion,
    preprocess_observation,
)


class SubwayAction(IntEnum):
    NOOP = 0
    LEFT = 1
    RIGHT = 2
    JUMP = 3
    ROLL = 4
    HOVERBOARD = 5


ACTION_NAMES: dict[int, str] = {
    int(SubwayAction.NOOP): "NOOP",
    int(SubwayAction.LEFT): "LEFT",
    int(SubwayAction.RIGHT): "RIGHT",
    int(SubwayAction.JUMP): "JUMP",
    int(SubwayAction.ROLL): "ROLL",
    int(SubwayAction.HOVERBOARD): "HOVERBOARD",
}


class SubwayEnvError(RuntimeError):
    """Raised when the Subway Surfers environment cannot enter or sustain gameplay."""


class SubwaySurfersEnv(gym.Env[np.ndarray, int]):
    """Standard Gymnasium environment wrapping Subway Surfers over Android gRPC.

    Observation:
        Channel-first ``uint8`` stack of shape ``(C * frame_stack, obs_height, obs_width)``
        (default ``(12, 120, 84)`` for 4 stacked RGB frames), directly compatible with
        Stable-Baselines3 ``CnnPolicy`` and custom PyTorch CNN policies.

    Action space:
        ``Discrete(5)``: ``0=NOOP, 1=LEFT, 2=RIGHT, 3=JUMP, 4=ROLL``
        (or ``Discrete(6)`` with ``5=HOVERBOARD`` when ``control.enable_hoverboard=True``).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        config: SubwayEnvConfig | None = None,
        *,
        backend: SubwayBackend | None = None,
        render_mode: str | None = None,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode!r}")
        self.config = config or SubwayEnvConfig()
        self.render_mode = render_mode
        self._owns_backend = backend is None
        self._backend: SubwayBackend | None = backend
        self._clock = clock_fn or time.monotonic
        self._sleep = sleep_fn or time.sleep
        self._detector = SubwayScreenDetector(
            self.config.detection,
            ref_width=self.config.transport.capture_width,
            ref_height=self.config.transport.capture_height,
        )

        n_actions = 6 if self.config.control.enable_hoverboard else 5
        self.action_space = spaces.Discrete(n_actions)
        if self.config.observation.obs_mode == "features":
            self.observation_space = spaces.Box(
                low=0.0,
                high=1.0,
                shape=self.config.observation.observation_shape,
                dtype=np.float32,
            )
        else:
            self.observation_space = spaces.Box(
                low=0,
                high=255,
                shape=self.config.observation.observation_shape,
                dtype=np.uint8,
            )

        self._frame_stack: deque[np.ndarray] = deque(maxlen=self.config.observation.frame_stack)
        self._last_rgb: np.ndarray | None = None
        self._last_single_obs: np.ndarray | None = None
        self._last_motion_obs: np.ndarray | None = None
        self._last_step_time: float | None = None
        self._episode_start_time: float | None = None
        self._episode_steps: int = 0
        self._episode_return: float = 0.0
        self._episode_count: int = 0
        self._static_frame_streak: int = 0
        self._lateral_history: deque[tuple[int, int]] = deque(maxlen=8)
        self._action_counts: dict[str, int] = {}
        self._episode_active: bool = False
        self._paused: bool = False
        self._tracked_lane: int = 1
        self._jump_timer: float = 0.0
        self._roll_timer: float = 0.0
        self._prev_action: int = int(SubwayAction.NOOP)

    def _get_backend(self) -> SubwayBackend:
        if self._backend is None:
            self._backend = SubwayGrpcBackend(self.config.transport)
        return self._backend

    def _stacked_obs(self) -> np.ndarray:
        dtype = np.float32 if self.config.observation.obs_mode == "features" else np.uint8
        return np.concatenate(list(self._frame_stack), axis=0).astype(dtype, copy=False)

    def _encode_single_obs(self, rgb: np.ndarray) -> np.ndarray:
        if self.config.observation.obs_mode == "features":
            summary = extract_lane_grid(rgb, fallback_lane=self._tracked_lane)
            self._tracked_lane = summary.estimated_lane
            return pack_feature_vector(
                summary.lane_probs,
                is_jumping=1.0 if self._jump_timer > 0.0 else 0.0,
                is_rolling=1.0 if self._roll_timer > 0.0 else 0.0,
                guard_close=summary.guard_close,
                grid=summary.grid,
                prev_action=self._prev_action,
            )
        return preprocess_observation(rgb, self.config.observation)

    def _dispatch_action(self, action: int) -> None:
        backend = self._get_backend()
        ui = self.config.ui
        ctrl = self.config.control
        if action == SubwayAction.NOOP:
            return
        if action == SubwayAction.LEFT:
            backend.swipe(*ui.swipe_left, steps=ctrl.swipe_steps, duration_seconds=ctrl.swipe_duration_seconds)
        elif action == SubwayAction.RIGHT:
            backend.swipe(*ui.swipe_right, steps=ctrl.swipe_steps, duration_seconds=ctrl.swipe_duration_seconds)
        elif action == SubwayAction.JUMP:
            backend.swipe(*ui.swipe_up, steps=ctrl.swipe_steps, duration_seconds=ctrl.swipe_duration_seconds)
        elif action == SubwayAction.ROLL:
            backend.swipe(*ui.swipe_down, steps=ctrl.swipe_steps, duration_seconds=ctrl.swipe_duration_seconds)
        elif action == SubwayAction.HOVERBOARD:
            backend.double_tap(*ui.hoverboard_tap)
        else:
            raise ValueError(f"Unsupported SubwayAction: {action}")

    def _compute_flapping_penalty(self, action: int) -> float:
        """Penalize rapid double reversals (L->R->L or R->L->R) inside a short window."""
        if action not in (SubwayAction.LEFT, SubwayAction.RIGHT):
            return 0.0
        step_idx = self._episode_steps
        window = self.config.reward.flapping_window_steps
        recent = [a for s, a in self._lateral_history if (step_idx - s) <= window]
        self._lateral_history.append((step_idx, action))
        if len(recent) >= 2 and recent[-1] != action and recent[-2] == action:
            return float(self.config.reward.flapping_penalty)
        return 0.0

    def _alive_reward(self, step_idx: int) -> float:
        rcfg = self.config.reward
        return float(min(rcfg.alive_reward_cap, rcfg.alive_reward_base + rcfg.alive_reward_growth_per_step * step_idx))

    def _build_info(
        self,
        reading: ScreenReading,
        *,
        action: int | None = None,
        motion: float = 0.0,
        flapping_penalty: float = 0.0,
        termination_reason: str | None = None,
        step_gap_seconds: float | None = None,
    ) -> dict[str, Any]:
        now = self._clock()
        survival_s = 0.0 if self._episode_start_time is None else max(0.0, now - self._episode_start_time)
        info: dict[str, Any] = {
            "screen_state": reading.state.value,
            "episode_index": self._episode_count,
            "episode_steps": self._episode_steps,
            "survival_seconds": survival_s,
            "episode_return": self._episode_return,
            "frame_motion": motion,
            "flapping_penalty": flapping_penalty,
            "pause_blue_fraction": reading.pause_blue_fraction,
            "pause_white_fraction": reading.pause_white_fraction,
            "play_green_fraction": reading.play_green_fraction,
            "revive_white_fraction": reading.revive_white_fraction,
            "high_score_orange_fraction": reading.high_score_orange_fraction,
            "termination_reason": termination_reason,
        }
        if action is not None:
            info["action_name"] = ACTION_NAMES.get(action, str(action))
        if step_gap_seconds is not None:
            info["step_gap_seconds"] = step_gap_seconds
        if termination_reason is not None:
            info["action_counts"] = dict(self._action_counts)
        return info

    def pause_game(self) -> bool:
        """Tap the top-left pause icon if active gameplay is visible."""
        if self._paused:
            return True
        backend = self._get_backend()
        rgb, _ = backend.capture_frame()
        reading = self._detector.classify(rgb)
        if reading.state == SubwayScreenState.GAMEPLAY:
            backend.tap(*self.config.ui.pause_button_tap)
            self._paused = True
            return True
        return False

    def resume_game(self) -> bool:
        """Resume gameplay after pause_game() and reset the stall clock."""
        if not self._paused:
            return False
        backend = self._get_backend()
        backend.tap(*self.config.ui.resume_button_tap)
        self._sleep(0.4)
        self._paused = False
        self._last_step_time = self._clock()
        return True

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        backend = self._get_backend()
        if hasattr(backend, "reset_state"):
            backend.reset_state()
        ui = self.config.ui
        deadline = self._clock() + self.config.control.reset_timeout_seconds
        reading: ScreenReading | None = None
        rgb: np.ndarray | None = None
        fallback_attempt = 0

        while True:
            rgb, _ = backend.capture_frame()
            reading = self._detector.classify(rgb)
            if reading.state == SubwayScreenState.GAMEPLAY:
                break
            if self._clock() >= deadline:
                raise SubwayEnvError(
                    f"Timed out waiting for Subway Surfers gameplay during reset "
                    f"(last_state={reading.state.value}, pause_b={reading.pause_blue_fraction:.3f}, "
                    f"play_g={reading.play_green_fraction:.3f}, revive_w={reading.revive_white_fraction:.3f})."
                )
            if reading.state == SubwayScreenState.RESULTS:
                backend.tap(*ui.play_button_tap)
                self._sleep(0.55)
            elif reading.state == SubwayScreenState.HIGH_SCORE:
                backend.tap(*ui.high_score_continue_tap)
                self._sleep(0.55)
            elif reading.state == SubwayScreenState.REVIVE:
                # Never tap the green Continue button (which spends keys/ads); tap the top safe margin
                # or let the short revive timer advance to the Results screen.
                backend.tap(*ui.revive_skip_tap)
                self._sleep(0.45)
            else:
                # Alternate between safe title tap and modal close X so promo modals
                # (e.g. Play with Friends) dismiss cleanly without touching banners.
                if fallback_attempt % 2 == 0:
                    backend.tap(*ui.title_play_tap)
                else:
                    backend.tap(*ui.modal_close_tap)
                fallback_attempt += 1
                self._sleep(0.55)

        assert rgb is not None and reading is not None
        # Wait past the ~1.0s side-angle intro camera swoop so episode step 1 begins with
        # the camera locked squarely behind Jake on the 3-lane track.
        if self.config.control.intro_settle_seconds > 0.0 and not hasattr(backend, "reset_state"):
            self._sleep(self.config.control.intro_settle_seconds)
            rgb2, _ = backend.capture_frame()
            reading2 = self._detector.classify(rgb2)
            if reading2.state == SubwayScreenState.GAMEPLAY:
                rgb, reading = rgb2, reading2

        self._tracked_lane = 1
        self._jump_timer = 0.0
        self._roll_timer = 0.0
        self._prev_action = int(SubwayAction.NOOP)

        single = self._encode_single_obs(rgb)
        motion_obs = preprocess_observation(rgb, self.config.observation)
        self._frame_stack.clear()
        for _ in range(self.config.observation.frame_stack):
            self._frame_stack.append(single)

        now = self._clock()
        self._last_rgb = rgb
        self._last_single_obs = single
        self._last_motion_obs = motion_obs
        self._last_step_time = now
        self._episode_start_time = now
        self._episode_steps = 0
        self._episode_return = 0.0
        self._episode_count += 1
        self._static_frame_streak = 0
        self._lateral_history.clear()
        self._action_counts = {ACTION_NAMES[i]: 0 for i in range(self.action_space.n)}
        self._episode_active = True
        self._paused = False

        return self._stacked_obs(), self._build_info(reading)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self._episode_active:
            raise SubwayEnvError("Cannot call step() before reset() or after an episode ended.")
        act = int(action)
        if not self.action_space.contains(act):
            raise ValueError(f"Action {act} is outside action_space {self.action_space}")

        ctrl = self.config.control
        now_start = self._clock()
        step_gap = 0.0 if self._last_step_time is None else max(0.0, now_start - self._last_step_time)

        # Parent-stall truncation guard: if the caller blocked (e.g. policy update) longer than
        # max_step_gap_seconds while the real-time game kept running, truncate cleanly without
        # charging a false crash penalty.
        if self._episode_steps > 0 and step_gap > ctrl.max_step_gap_seconds:
            rgb, _ = self._get_backend().capture_frame()
            reading = self._detector.classify(rgb)
            single = self._encode_single_obs(rgb)
            self._frame_stack.append(single)
            self._last_rgb = rgb
            self._last_single_obs = single
            self._episode_active = False
            info = self._build_info(
                reading,
                action=act,
                termination_reason="parent_stall_truncation",
                step_gap_seconds=step_gap,
            )
            return self._stacked_obs(), 0.0, False, True, info

        self._dispatch_action(act)
        if act == SubwayAction.LEFT:
            self._tracked_lane = max(0, self._tracked_lane - 1)
        elif act == SubwayAction.RIGHT:
            self._tracked_lane = min(2, self._tracked_lane + 1)
        elif act == SubwayAction.JUMP:
            self._roll_timer = 0.0
            if self._jump_timer <= 0.0:
                self._jump_timer = 0.56
        elif act == SubwayAction.ROLL:
            self._jump_timer = 0.0
            self._roll_timer = 0.56
        self._prev_action = act

        if ctrl.post_action_delay_seconds > 0.0:
            self._sleep(ctrl.post_action_delay_seconds)

        elapsed = self._clock() - now_start
        remaining = ctrl.step_interval_seconds - elapsed
        if remaining > 0.0:
            self._sleep(remaining)

        rgb, _ = self._get_backend().capture_frame()
        now_end = self._clock()
        dt_step = max(0.0, now_end - now_start)
        self._jump_timer = max(0.0, self._jump_timer - dt_step)
        self._roll_timer = max(0.0, self._roll_timer - dt_step)

        reading = self._detector.classify(rgb)
        single = self._encode_single_obs(rgb)
        motion_obs = preprocess_observation(rgb, self.config.observation)
        motion = 0.0 if self._last_motion_obs is None else compute_frame_motion(self._last_motion_obs, motion_obs)
        self._frame_stack.append(single)
        self._last_rgb = rgb
        self._last_single_obs = single
        self._last_motion_obs = motion_obs
        self._last_step_time = now_end

        self._episode_steps += 1
        name = ACTION_NAMES.get(act, str(act))
        self._action_counts[name] = self._action_counts.get(name, 0) + 1

        if motion < ctrl.freeze_mean_abs_diff_threshold:
            self._static_frame_streak += 1
        else:
            self._static_frame_streak = 0

        terminated = False
        truncated = False
        termination_reason: str | None = None
        flapping_penalty = 0.0

        if reading.state != SubwayScreenState.GAMEPLAY:
            terminated = True
            termination_reason = f"crash_{reading.state.value}"
            reward = float(self.config.reward.crash_penalty)
        elif self._static_frame_streak >= ctrl.freeze_frame_limit:
            truncated = True
            termination_reason = "frozen_screen"
            reward = 0.0
        elif self._episode_start_time is not None and (now_end - self._episode_start_time) >= ctrl.max_episode_seconds:
            truncated = True
            termination_reason = "time_limit"
            reward = self._alive_reward(self._episode_steps)
        else:
            flapping_penalty = self._compute_flapping_penalty(act)
            act_cost = float(self.config.reward.action_cost) if act != SubwayAction.NOOP else 0.0
            reward = self._alive_reward(self._episode_steps) + act_cost + flapping_penalty

        self._episode_return += reward
        if terminated or truncated:
            self._episode_active = False

        info = self._build_info(
            reading,
            action=act,
            motion=motion,
            flapping_penalty=flapping_penalty,
            termination_reason=termination_reason,
            step_gap_seconds=step_gap,
        )
        return self._stacked_obs(), reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            return None if self._last_rgb is None else self._last_rgb.copy()
        return None

    def close(self) -> None:
        if self._owns_backend and self._backend is not None:
            self._backend.close()
            self._backend = None


def make_subway_env(
    config_path: str | None = None,
    *,
    config: SubwayEnvConfig | None = None,
    backend: SubwayBackend | None = None,
    render_mode: str | None = None,
) -> SubwaySurfersEnv:
    cfg = config if config is not None else (
        SubwayEnvConfig.from_file(config_path) if config_path else SubwayEnvConfig()
    )
    return SubwaySurfersEnv(config=cfg, backend=backend, render_mode=render_mode)


def register_subway_env(env_id: str = "DawnSubwaySurfers-v0") -> None:
    """Register the Subway Surfers Gymnasium environment idempotently."""
    if env_id not in gym.envs.registry:
        gym.register(
            id=env_id,
            entry_point="dawn_rl.subway.env:SubwaySurfersEnv",
            nondeterministic=True,
        )
