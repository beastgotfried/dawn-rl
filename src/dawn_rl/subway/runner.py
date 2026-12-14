"""Native 60 Hz stream / 10 Hz control runtime for Subway Surfers."""
from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
import json
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np
import torch

from .config import SubwayEnvConfig, SubwayRewardConfig
from .diagnostics import LatestOnlyWorker
from .env import ACTION_NAMES, SubwayAction
from .experience import save_episode
from .features import LaneFeatureSummary, extract_lane_grid, pack_feature_vector
from .hud import HudDeltaTracker, HudReading, SubwayHudReader
from .imitation import HumanSwipeListener, KeyboardActionServer, SubwayVisionBot
from .learner import SubwayPPOConfig, SubwayPPOLearner, SubwayRolloutBatch, train_dawn_bc
from .overlay import SubwayOverlayClient
from .policy import (
    CRITIC_STATE_PREFIXES,
    SubwayImpalaActorCritic,
    SubwayPolicyConfig,
    lane_action_mask,
    load_subway_checkpoint,
)
from .stream import SubwayStreamClient
from .vision import SubwayScreenDetector, SubwayScreenState, find_close_button, preprocess_observation, tap_to_continue_point
from .vision_debug import render_vision, write_jpeg_atomic


DEFAULT_VISION_PATH = "artifacts/subway-live/vision.jpg"
_FRESH_RUN_MAX_SCORE = 60


def _write_vision(
    path: str | Path,
    rgb: np.ndarray,
    summary: LaneFeatureSummary,
    tracked_lane: int,
    *,
    model_input: np.ndarray | None,
) -> None:
    """Render and write one captured diagnostic job outside the control thread."""
    picture = render_vision(rgb, summary, tracked_lane, model_input=model_input)
    write_jpeg_atomic(path, picture)


_OBSERVATION_METADATA_KEYS = (
    "control_hz",
    "crop_top_fraction",
    "crop_bottom_fraction",
    "mask_overlay_band",
    "obs_width",
    "obs_height",
    "frame_stack",
)


def observation_metadata(config: SubwayEnvConfig, control_hz: float) -> dict[str, Any]:
    """Return the live observation settings stored with datasets and checkpoints."""
    obs = config.observation
    return {
        "control_hz": float(control_hz),
        "crop_top_fraction": float(obs.crop_top_fraction),
        "crop_bottom_fraction": float(obs.crop_bottom_fraction),
        "mask_overlay_band": list(obs.mask_overlay_band) if obs.mask_overlay_band is not None else None,
        "obs_width": int(obs.obs_width),
        "obs_height": int(obs.obs_height),
        "frame_stack": int(obs.frame_stack),
    }


def observation_metadata_mismatches(
    stored: Mapping[str, Any],
    live: Mapping[str, Any],
) -> list[str]:
    """Return human-readable differences in observation compatibility settings."""
    return [
        f"{key}: checkpoint={stored.get(key)!r}, live={live[key]!r}"
        for key in _OBSERVATION_METADATA_KEYS
        if stored.get(key) != live[key]
    ]


def _validate_checkpoint_observation(
    stored: dict[str, Any] | None,
    live: dict[str, Any],
) -> None:
    if stored is None:
        print("WARNING: checkpoint has no observation metadata; compatibility was not verified.", flush=True)
        return
    mismatches = observation_metadata_mismatches(stored, live)
    if mismatches:
        raise ValueError("Checkpoint observation metadata mismatch: " + "; ".join(mismatches))


class LaneTracker:
    """Track the discrete lane with a short post-swipe vision lock."""

    def __init__(self, lane: int = 1, *, lock_seconds: float = 0.18) -> None:
        self.lock_seconds = float(lock_seconds)
        self.lane = int(np.clip(lane, 0, 2))
        self.lock_until = 0.0

    def reset(self, lane: int = 1) -> None:
        self.lane = int(np.clip(lane, 0, 2))
        self.lock_until = 0.0

    def dispatch(self, action: int, now: float) -> int:
        """Apply a lateral action and lock vision reconciliation for 0.18 seconds."""
        if action == SubwayAction.LEFT:
            self.lane = max(0, self.lane - 1)
        elif action == SubwayAction.RIGHT:
            self.lane = min(2, self.lane + 1)
        if action in (SubwayAction.LEFT, SubwayAction.RIGHT):
            self.lock_until = float(now) + self.lock_seconds
        return self.lane

    def reconcile(self, estimated_lane: int, visual_confident: bool, now: float) -> int:
        """Use confident vision only after the dispatch lock expires."""
        if visual_confident and float(now) >= self.lock_until:
            self.lane = int(np.clip(estimated_lane, 0, 2))
        return self.lane


def compute_step_reward(
    config: SubwayRewardConfig,
    action: int,
    step_idx: int,
    crashed: bool,
    lateral_history: deque[tuple[int, int]],
) -> float:
    """Compute one reward from per-step config values, with no timing or stream I/O."""
    if crashed:
        return float(config.crash_penalty)
    alive = min(
        config.alive_reward_cap,
        config.alive_reward_base + config.alive_reward_growth_per_step * step_idx,
    )
    action_cost = float(config.action_cost) if action != SubwayAction.NOOP else 0.0
    flapping = 0.0
    if action in (SubwayAction.LEFT, SubwayAction.RIGHT):
        recent = [
            past_action
            for past_step, past_action in lateral_history
            if step_idx - past_step <= config.flapping_window_steps
        ]
        lateral_history.append((step_idx, action))
        if len(recent) >= 2 and recent[-1] != action and recent[-2] == action:
            flapping = float(config.flapping_penalty)
    return float(alive + action_cost + flapping)


def compute_coin_reward(config: SubwayRewardConfig, coin_delta: int) -> float:
    """Return the clipped coin reward for a single control tick."""
    return float(min(config.coin_reward_max_per_step, config.coin_reward * max(0, coin_delta)))


def exploration_action(
    bot_action: int,
    action_mask: list[bool],
    steps_since_action: int,
    rng: np.random.Generator,
    *,
    rate: float,
    min_gap_steps: int = 5,
) -> int:
    """Return the bot action, or now and then a random legal action on a quiet step.

    Random actions give labelled swipes that no obstacle explains. An action reader that
    is trained on such data must use the motion on screen, not the scene, to name the action.
    """
    if bot_action != SubwayAction.NOOP or steps_since_action < min_gap_steps or rng.random() >= rate:
        return int(bot_action)
    choices = [a for a in (SubwayAction.LEFT, SubwayAction.RIGHT, SubwayAction.JUMP, SubwayAction.ROLL) if action_mask[a]]
    weights = np.array([0.15 if a in (SubwayAction.LEFT, SubwayAction.RIGHT) else 0.35 for a in choices])
    return int(rng.choice(choices, p=weights / weights.sum()))


def place_key_label(episode_actions: list[int], pending: int, action_mask: list[bool]) -> int:
    """Store the label of a key that was already sent to the game; return the current step's label.

    The key arrived after the previous step's picture was taken and before the current one,
    so it belongs to the previous step: that picture is what the player saw. When the
    previous step has an action already, the label stays on the current step. A swipe into
    the side wall is not a useful example and gets no label.
    """
    if pending == SubwayAction.NOOP or not action_mask[pending]:
        return int(SubwayAction.NOOP)
    if episode_actions and episode_actions[-1] == SubwayAction.NOOP:
        episode_actions[-1] = int(pending)
        return int(SubwayAction.NOOP)
    return int(pending)


def pretrain_critic(
    learner: SubwayPPOLearner,
    dataset_paths: list[str],
    reward: SubwayRewardConfig,
    *,
    epochs: int = 4,
    batch_size: int = 64,
    learning_rate: float = 5e-4,
    holdout_every: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit the critic to the discounted returns of recorded episodes of the start policy.

    Live PPO sees about 7 crashes per update, too few to train a critic from zero in the
    first hours. Recorded bot episodes hold the same information and cost no live time.
    Every `holdout_every`-th episode is held out; the critic state of the best held-out
    explained variance is kept. Only critic parameters change.
    """
    gamma = learner.config.gamma
    screens_parts: list[np.ndarray] = []
    telemetry_parts: list[np.ndarray] = []
    return_parts: list[np.ndarray] = []
    held_parts: list[np.ndarray] = []
    episode_count = 0
    for path in dataset_paths:
        data = np.load(path, allow_pickle=False)
        actions = data["actions"]
        summary = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
        returns = np.zeros(len(actions), dtype=np.float32)
        held = np.zeros(len(actions), dtype=bool)
        start = 0
        for episode in summary["episodes"]:
            stop = start + int(episode["steps"])
            history: deque[tuple[int, int]] = deque(maxlen=12)
            rewards = [compute_step_reward(reward, int(actions[t]), k, False, history) for k, t in enumerate(range(start, stop), start=1)]
            rewards[-1] = float(reward.crash_penalty)  # recorded episodes end at the crash, trimmed like the live back-dating
            running = 0.0
            for offset in range(len(rewards) - 1, -1, -1):
                running = rewards[offset] + gamma * running
                returns[start + offset] = running
            if episode_count % holdout_every == holdout_every - 1:
                held[start:stop] = True
            episode_count += 1
            start = stop
        if start != len(actions):
            raise ValueError(f"Episode lengths do not match the dataset: {path}")
        screens_parts.append(data["screens"])
        telemetry_parts.append(data["telemetry"].astype(np.float32))
        return_parts.append(returns)
        held_parts.append(held)
    screens = np.concatenate(screens_parts)
    telemetry = torch.as_tensor(np.concatenate(telemetry_parts))
    returns_all = torch.as_tensor(np.concatenate(return_parts))
    held_all = np.concatenate(held_parts)
    train_idx, held_idx = np.flatnonzero(~held_all), np.flatnonzero(held_all)
    if len(train_idx) == 0 or len(held_idx) == 0:
        raise ValueError("Critic pretraining needs at least `holdout_every` recorded episodes")

    model, device = learner.model, learner.device
    critic_params = model.critic_parameters()
    optimizer = torch.optim.Adam(critic_params, lr=learning_rate)
    rng = np.random.default_rng(seed)

    def held_out_ev() -> float:
        model.eval()
        predicted: list[Tensor] = []
        with torch.no_grad():
            for s in range(0, len(held_idx), 256):
                idx = held_idx[s : s + 256]
                predicted.append(model(torch.as_tensor(screens[idx]).to(device), telemetry[idx].to(device))[1].cpu())
        target = returns_all[held_idx]
        return float(1.0 - torch.var(target - torch.cat(predicted)) / torch.var(target))

    history_ev = [round(held_out_ev(), 4)]
    best_ev, best_state = history_ev[0], {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith(CRITIC_STATE_PREFIXES)}
    for _ in range(epochs):
        model.train()
        order = rng.permutation(train_idx)
        for s in range(0, len(order), batch_size):
            idx = np.sort(order[s : s + batch_size])
            _, value = model(torch.as_tensor(screens[idx]).to(device), telemetry[idx].to(device))
            loss = 0.5 * ((value - returns_all[idx].to(device)) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
            optimizer.step()
        history_ev.append(round(held_out_ev(), 4))
        if history_ev[-1] > best_ev:
            best_ev = history_ev[-1]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith(CRITIC_STATE_PREFIXES)}
    model.load_state_dict(best_state, strict=False)
    model.eval()
    return {
        "event": "critic_pretrain",
        "episodes": episode_count,
        "train_steps": int(len(train_idx)),
        "held_out_steps": int(len(held_idx)),
        "gamma": gamma,
        "held_out_ev_by_epoch": history_ev,
        "kept_ev": round(best_ev, 4),
    }


class RoofTracker:
    """Track elevated steps and ramp entries, with a short off-roof filter for flicker."""

    def __init__(self, *, entry_after_off_steps: int = 5) -> None:
        self.entry_after_off_steps = int(entry_after_off_steps)
        self.on_roof = False
        self.off_steps = 99
        self.steps = 0
        self.entries = 0
        self.pending_entries = 0

    def reset(self) -> None:
        self.on_roof = False
        self.off_steps = 99
        self.steps = 0
        self.entries = 0
        self.pending_entries = 0

    def update(self, on_roof: bool) -> int:
        """Return the number of new ramp entries on this step."""
        new_entries = 0
        if on_roof:
            self.steps += 1
            if self.off_steps >= self.entry_after_off_steps:
                new_entries = 1
            self.entries += new_entries
            self.pending_entries += new_entries
            self.off_steps = 0
        else:
            self.off_steps += 1
        self.on_roof = bool(on_roof)
        return new_entries

    def take_pending_entries(self) -> int:
        pending = self.pending_entries
        self.pending_entries = 0
        return pending


def compute_roof_reward(config: SubwayRewardConfig, on_roof: bool, new_entries: int) -> float:
    """Auxiliary reward for using an elevated route; zero when shaping is disabled."""
    return float((config.roof_step_reward if on_roof else 0.0) + config.ramp_entry_reward * new_entries)


class StumbleDetector:
    """Detect the guard closing in after a stumble, from the guard-proximity feature.

    The guard is also close during the first seconds of a run and the feature flickers, so
    the detector fires only after the guard was away for `away_steps` steps in a row.
    This is a heuristic: it was checked by eye on a few recorded stumbles only.
    """

    def __init__(self, *, away_steps: int = 8, away_below: float = 0.25, close_at: float = 0.5) -> None:
        self.away_steps = int(away_steps)
        self.away_below = float(away_below)
        self.close_at = float(close_at)
        self._away_run = 0

    def reset(self) -> None:
        self._away_run = 0

    def update(self, guard_close: float) -> bool:
        if guard_close < self.away_below:
            self._away_run += 1
            return False
        if guard_close < self.close_at:
            return False
        fired = self._away_run >= self.away_steps
        self._away_run = 0
        return fired


def backdate_crash(
    rewards: list[float],
    terminated: list[bool],
    truncated: list[bool],
    *,
    backdate_steps: int,
    crash_penalty: float,
) -> int:
    """Drop delayed crash steps and terminate the new last transition; return its kept length."""
    if not rewards:
        return 0
    # Heuristic: pause-icon loss lags physical impact, so discard the last k detected steps.
    keep = max(1, len(rewards) - max(0, int(backdate_steps)))
    del rewards[keep:]
    del terminated[keep:]
    del truncated[keep:]
    terminated[:] = [False] * keep
    truncated[:] = [False] * keep
    terminated[-1] = True
    rewards[-1] = float(crash_penalty)
    return keep


@dataclass
class TransitionBuffer:
    """Parallel arrays for one episode or a completed multi-episode rollout."""

    screens: list[np.ndarray] = field(default_factory=list)
    telemetry: list[np.ndarray] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    old_log_probs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    terminated: list[bool] = field(default_factory=list)
    truncated: list[bool] = field(default_factory=list)
    next_values: list[float] = field(default_factory=list)
    action_masks: list[list[bool]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.actions)

    def append(
        self,
        *,
        screen: np.ndarray,
        telemetry: np.ndarray,
        action: int,
        log_prob: float,
        value: float,
        reward: float,
        terminated: bool,
        truncated: bool,
        next_value: float,
        action_mask: list[bool],
    ) -> None:
        self.screens.append(screen.copy())
        self.telemetry.append(telemetry.copy())
        self.actions.append(action)
        self.old_log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.terminated.append(terminated)
        self.truncated.append(truncated)
        self.next_values.append(next_value)
        self.action_masks.append(action_mask)

    def extend(self, other: TransitionBuffer) -> None:
        self.screens.extend(other.screens)
        self.telemetry.extend(other.telemetry)
        self.actions.extend(other.actions)
        self.old_log_probs.extend(other.old_log_probs)
        self.values.extend(other.values)
        self.rewards.extend(other.rewards)
        self.terminated.extend(other.terminated)
        self.truncated.extend(other.truncated)
        self.next_values.extend(other.next_values)
        self.action_masks.extend(other.action_masks)

    def apply_crash_backdate(self, backdate_steps: int, crash_penalty: float) -> None:
        keep = backdate_crash(
            self.rewards,
            self.terminated,
            self.truncated,
            backdate_steps=backdate_steps,
            crash_penalty=crash_penalty,
        )
        for values in (
            self.screens,
            self.telemetry,
            self.actions,
            self.old_log_probs,
            self.values,
            self.next_values,
            self.action_masks,
        ):
            del values[keep:]


def exploration_is_safe(telemetry: np.ndarray) -> bool:
    """Return true only when no train or barrier is close in any lane.

    Random swipes are for discovery on open track, not for steering into an obstacle.
    """
    grid = np.asarray(telemetry[6:78], dtype=np.float32).reshape(3, 6, 4)
    return bool((grid[:, :2, 0] < 0.42).all() and (grid[:, :4, 1:3] < 0.5).all())


def mix_action_with_exploration(
    action: int,
    log_prob: float,
    probs: list[float],
    action_mask: list[bool],
    rng: np.random.Generator,
    epsilon: float,
) -> tuple[int, float]:
    """Return an action and its log probability under the epsilon/policy behaviour mixture."""
    allowed = np.flatnonzero(np.asarray(action_mask, dtype=bool))
    if allowed.size == 0 or epsilon <= 0.0:
        return int(action), float(log_prob)
    chosen = int(rng.choice(allowed)) if rng.random() < epsilon else int(action)
    behaviour = (1.0 - epsilon) * probs[chosen] + epsilon / float(allowed.size)
    return chosen, float(np.log(max(behaviour, 1e-12)))


def _policy_decision(
    model: SubwayImpalaActorCritic,
    screen: np.ndarray,
    telemetry: np.ndarray,
    action_mask: list[bool],
    *,
    device: str | torch.device,
    deterministic: bool = False,
    explore_epsilon: float = 0.0,
    explore_rng: np.random.Generator | None = None,
    explore_allowed: bool = True,
) -> tuple[int, float, float, list[float]]:
    """Run the sole policy forward pass for one control tick."""
    x_scr = torch.as_tensor(screen, dtype=torch.uint8, device=device).unsqueeze(0)
    x_tel = torch.as_tensor(telemetry, dtype=torch.float32, device=device).unsqueeze(0)
    x_mask = torch.tensor([action_mask], dtype=torch.bool, device=device)
    with torch.no_grad():
        action, log_prob, _, value, probs = model.act_and_evaluate(
            x_scr,
            x_tel,
            action_mask=x_mask,
            deterministic=deterministic,
        )
    action_int = int(action.item())
    logp = float(log_prob.item())
    probs_list = probs[0].detach().cpu().tolist()
    if explore_rng is not None and explore_epsilon > 0.0 and explore_allowed:
        action_int, logp = mix_action_with_exploration(action_int, logp, probs_list, action_mask, explore_rng, explore_epsilon)
    return (
        action_int,
        logp,
        float(value.item()),
        probs_list,
    )


def _bootstrap_value(
    model: SubwayImpalaActorCritic,
    screen: np.ndarray,
    telemetry: np.ndarray,
    *,
    device: str | torch.device,
) -> float:
    """Evaluate value only for a truncated episode boundary."""
    x_scr = torch.as_tensor(screen, dtype=torch.uint8, device=device).unsqueeze(0)
    x_tel = torch.as_tensor(telemetry, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        _, value = model(x_scr, x_tel)
    return float(value.item())


class SubwayLiveRuntime:
    """10 Hz real-time controller backed by continuous 60 Hz gRPC streaming."""

    def __init__(
        self,
        config: SubwayEnvConfig,
        *,
        control_hz: float = 10.0,
        stream: SubwayStreamClient | None = None,
        vision_path: str | Path | None = None,
        overlay: SubwayOverlayClient | None = None,
    ) -> None:
        self.config = config
        self._vision_path = Path(vision_path) if vision_path else None
        self._overlay = overlay
        self._vision_worker: LatestOnlyWorker | None = None
        self._overlay_worker: LatestOnlyWorker | None = None
        self.control_hz = float(control_hz)
        self.control_period = 1.0 / self.control_hz
        self._owns_stream = stream is None
        self.stream = stream or SubwayStreamClient(
            config.transport,
            config.observation,
            config.ui,
            swipe_steps=config.control.swipe_steps,
            swipe_duration_seconds=config.control.swipe_duration_seconds,
        )
        self.detector = SubwayScreenDetector(
            config.detection,
            ref_width=config.transport.capture_width,
            ref_height=config.transport.capture_height,
        )
        self.hud = SubwayHudReader()
        self.hud_tracker = HudDeltaTracker()
        self.roof = RoofTracker()
        self.stumble = StumbleDetector()
        # Screen states met on the way into the current run; a normal restart passes the results screen.
        self.last_navigation: list[str] = []
        self.last_guard_close = 0.0
        self.last_feature_summary: LaneFeatureSummary | None = None
        self.last_observation_captured_at: float | None = None
        self.lane_tracker = LaneTracker()
        self._jump_timer = 0.0
        self._roll_timer = 0.0
        self._prev_action = int(SubwayAction.NOOP)
        self._lateral_hist: deque[tuple[int, int]] = deque(maxlen=12)

    @property
    def _tracked_lane(self) -> int:
        return self.lane_tracker.lane

    @_tracked_lane.setter
    def _tracked_lane(self, lane: int) -> None:
        self.lane_tracker.lane = int(np.clip(lane, 0, 2))

    def start(self) -> None:
        self.stream.start()
        # Each sink needs its own slot: an overlay reconnect must not drop every vision image.
        if self._vision_path is not None and self._vision_worker is None:
            self._vision_worker = LatestOnlyWorker("subway-vision")
            self._vision_worker.start()
        if self._overlay is not None and self._overlay.enabled and self._overlay_worker is None:
            self._overlay_worker = LatestOnlyWorker("subway-overlay", on_stop=self._overlay.close)
            self._overlay_worker.start()

    def close(self) -> None:
        try:
            for worker in (self._vision_worker, self._overlay_worker):
                if worker is not None and not worker.close():
                    print(f"WARNING: {worker.name} did not stop before the deadline.", flush=True)
        finally:
            if self._owns_stream:
                self.stream.close()

    def publish_overlay(
        self,
        *,
        action_probs: Sequence[float],
        current_lane: int,
        chosen_action: int,
        value_estimate: float | None,
        tag: str = "DAWN-RL",
        action_mask: Sequence[bool] | None = None,
    ) -> bool:
        """Queue one overlay decision without connecting or sending on the control thread."""
        if self._overlay is None or self._overlay_worker is None:
            return False
        job = partial(
            self._overlay.publish,
            action_probs=tuple(action_probs),
            current_lane=int(current_lane),
            chosen_action=int(chosen_action),
            value_estimate=None if value_estimate is None else float(value_estimate),
            tag=str(tag),
            action_mask=None if action_mask is None else tuple(action_mask),
        )
        return self._overlay_worker.submit(job)

    def publish_scripted_overlay(
        self,
        *,
        chosen_action: int,
        current_lane: int,
        tag: str,
        action_mask: Sequence[bool] | None = None,
    ) -> bool:
        """Queue a scripted choice with the existing one-hot overlay protocol."""
        one_hot = [1.0 if index == int(chosen_action) else 0.0 for index in range(len(ACTION_NAMES))]
        return self.publish_overlay(
            action_probs=one_hot,
            current_lane=current_lane,
            chosen_action=chosen_action,
            value_estimate=None,
            tag=tag,
            action_mask=action_mask,
        )

    def hud_step(self, rgb: np.ndarray) -> tuple[int, int]:
        """Read the HUD and return the plausible (score_delta, coin_delta)."""
        return self.hud_tracker.update(self.read_hud(rgb))

    def read_hud(self, rgb: np.ndarray) -> HudReading:
        """Read score and coins; the frame is moved down when this screen has the HUD higher."""
        shift = self.config.detection.hud_top_shift * rgb.shape[1] // 540
        if shift:
            rgb = np.concatenate([np.zeros((shift, rgb.shape[1], 3), dtype=rgb.dtype), rgb], axis=0)
        return self.hud.read(rgb)

    def take_roof_reward(self) -> float:
        """Consume this step's ramp entries and return the configured roof reward."""
        return compute_roof_reward(self.config.reward, self.roof.on_roof, self.roof.take_pending_entries())

    def _encode_telemetry(
        self,
        rgb: np.ndarray,
        *,
        screen_stack: np.ndarray | None = None,
        now: float | None = None,
    ) -> np.ndarray:
        summary = extract_lane_grid(
            rgb,
            fallback_lane=self._tracked_lane,
            is_jumping=self._jump_timer > 0.0,
        )
        self.last_feature_summary = summary
        self.lane_tracker.reconcile(
            summary.estimated_lane,
            summary.visual_confident,
            time.monotonic() if now is None else now,
        )
        self.last_guard_close = float(summary.guard_close)
        self.roof.update(bool(summary.on_roof))
        if self._vision_path is not None and self._vision_worker is not None:
            newest = None
            if screen_stack is not None:
                newest = (
                    np.transpose(screen_stack[-3:], (1, 2, 0))
                    if screen_stack.shape[0] >= 3
                    else screen_stack[-1]
                )
            self._vision_worker.submit(partial(
                _write_vision,
                self._vision_path,
                rgb,
                summary,
                self._tracked_lane,
                model_input=newest,
            ))
        lane_probs = (
            1.0 if self._tracked_lane == 0 else 0.0,
            1.0 if self._tracked_lane == 1 else 0.0,
            1.0 if self._tracked_lane == 2 else 0.0,
        )
        return pack_feature_vector(
            lane_probs,
            is_jumping=1.0 if self._jump_timer > 0.0 else 0.0,
            is_rolling=1.0 if self._roll_timer > 0.0 else 0.0,
            guard_close=summary.guard_close,
            grid=summary.grid,
            prev_action=self._prev_action,
        )

    def current_action_mask(self) -> list[bool]:
        return lane_action_mask(self._tracked_lane, num_actions=5)

    def wait_for_gameplay(self, *, timeout_seconds: float = 60.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Navigate menus into gameplay; settle and reset only after a fresh navigation."""
        ui = self.config.ui
        deadline = time.monotonic() + timeout_seconds
        navigated = False
        self.last_navigation = []
        while True:
            frame, _ = self.stream.latest()
            reading = self.detector.classify(frame.rgb)
            if reading.state == SubwayScreenState.GAMEPLAY:
                break
            navigated = True
            self.last_navigation.append(reading.state.value)
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Timed out waiting for Subway gameplay (last={reading.state.value}, "
                    f"pause_b={reading.pause_blue_fraction:.3f}, play_g={reading.play_green_fraction:.3f})"
                )
            if reading.state == SubwayScreenState.RESULTS:
                self.stream.tap_sync(*ui.play_button_tap)
                time.sleep(0.50)
            elif reading.state == SubwayScreenState.HIGH_SCORE:
                self.stream.tap_sync(*ui.high_score_continue_tap)
                time.sleep(0.50)
            elif reading.state == SubwayScreenState.REVIVE:
                # Do not touch the revive card. Repeated outside taps can restart its countdown.
                time.sleep(0.50)
            else:
                # Unknown screen: close a menu or popup only through a close button that is
                # seen on the frame; with none in view, this is the start screen.
                close = find_close_button(frame.rgb)
                scale = self.config.transport.display_width / frame.rgb.shape[1]
                if close is not None:
                    self.stream.tap_sync(int(close[0] * scale), int(close[1] * scale))
                elif (continue_at := tap_to_continue_point(frame.rgb)) is not None:
                    self.stream.tap_sync(int(continue_at[0] * scale), int(continue_at[1] * scale))
                else:
                    self.stream.tap_sync(*ui.title_play_tap)
                time.sleep(0.55)

        if navigated:
            # Wait past the side-angle intro swoop before starting a fresh episode.
            if self.config.control.intro_settle_seconds > 0.0:
                time.sleep(self.config.control.intro_settle_seconds)
            self.stream.reset_history()
            self.lane_tracker.reset()
            self.hud_tracker.reset()
            self.roof.reset()
            self.stumble.reset()
            self._jump_timer = 0.0
            self._roll_timer = 0.0
            self._prev_action = int(SubwayAction.NOOP)
            self._lateral_hist.clear()
        frame, screen_stack = self.stream.latest()
        self.last_observation_captured_at = getattr(frame, "captured_at", None)
        telemetry = self._encode_telemetry(frame.rgb, screen_stack=screen_stack)
        return screen_stack, telemetry, frame.rgb

    def wait_for_game_over(self, *, timeout_seconds: float = 25.0) -> None:
        """Wait passively for a safety-truncated live episode to leave gameplay."""
        deadline = time.monotonic() + timeout_seconds
        while True:
            frame, _ = self.stream.latest()
            reading = self.detector.classify(frame.rgb)
            if reading.state != SubwayScreenState.GAMEPLAY:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for safety-truncated Subway episode to end")
            time.sleep(min(0.05, self.control_period))

    def pause_if_gameplay(self) -> bool:
        frame, _ = self.stream.latest()
        if self.detector.classify(frame.rgb).state == SubwayScreenState.GAMEPLAY:
            self.stream.tap_sync(*self.config.ui.pause_button_tap)
            time.sleep(0.20)
            return True
        return False

    def resume_if_paused(self) -> None:
        self.stream.tap_sync(*self.config.ui.resume_button_tap)
        time.sleep(0.35)

    def _apply_local_timers(self, action: int, dt: float, *, now: float | None = None) -> None:
        self.lane_tracker.dispatch(action, time.monotonic() if now is None else now)
        if action == SubwayAction.JUMP:
            self._roll_timer = 0.0
            if self._jump_timer <= 0.0:
                self._jump_timer = 0.56
        elif action == SubwayAction.ROLL:
            self._jump_timer = 0.0
            self._roll_timer = 0.56
        self._prev_action = action
        self._jump_timer = max(0.0, self._jump_timer - dt)
        self._roll_timer = max(0.0, self._roll_timer - dt)

    def _step_reward(self, action: int, step_idx: int, crashed: bool) -> float:
        return compute_step_reward(
            self.config.reward,
            action,
            step_idx,
            crashed,
            self._lateral_hist,
        )


def _load_cfg(path: str | None) -> SubwayEnvConfig:
    if path:
        return SubwayEnvConfig.from_file(path)
    default_path = Path("configs/subway/subway-surfers-android-v1.json")
    return SubwayEnvConfig.from_file(default_path) if default_path.is_file() else SubwayEnvConfig()


def _cmd_check(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args.config)
    rt = SubwayLiveRuntime(cfg, control_hz=args.control_hz)
    rt.start()
    try:
        time.sleep(1.0)
        diagnostics = rt.stream.diagnostics()
        frame, stack = rt.stream.latest()
        reading = rt.detector.classify(frame.rgb)
        start = time.perf_counter()
        telemetry = rt._encode_telemetry(frame.rgb, screen_stack=stack)
        feature_ms = (time.perf_counter() - start) * 1000.0

        model = SubwayImpalaActorCritic(SubwayPolicyConfig(telemetry_dim=int(telemetry.shape[0]))).to(args.device)
        model.eval()
        x_scr = torch.as_tensor(stack, dtype=torch.uint8, device=args.device).unsqueeze(0)
        x_tel = torch.as_tensor(telemetry, dtype=torch.float32, device=args.device).unsqueeze(0)
        with torch.no_grad():
            model.act_and_evaluate(x_scr, x_tel, deterministic=True)
            start = time.perf_counter()
            for _ in range(20):
                model.act_and_evaluate(x_scr, x_tel, deterministic=True)
            inference_ms = (time.perf_counter() - start) * 1000.0 / 20.0

        print(json.dumps({
            "engine": "dawn_rl_native_60hz_10hz",
            "control_hz": args.control_hz,
            "stream": diagnostics,
            "screen_state": reading.state.value,
            "stack_shape": list(stack.shape),
            "telemetry_dim": int(telemetry.shape[0]),
            "feature_extract_ms": round(feature_ms, 2),
            "policy_infer_ms": round(inference_ms, 2),
            "device": args.device,
        }, indent=2))
    finally:
        rt.close()
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args.config)
    overlay = SubwayOverlayClient(
        enabled=args.source in ("bot", "explore", "keys") and not args.no_overlay
    )
    rt = SubwayLiveRuntime(
        cfg,
        control_hz=args.control_hz,
        vision_path=args.vision_path,
        overlay=overlay,
    )
    rt.start()
    listener = HumanSwipeListener(serial=args.serial) if args.source == "human" else None
    scripted = args.source in ("bot", "explore")
    bot = (
        SubwayVisionBot(
            action_cooldown_steps=max(2, int(round(args.control_hz * 0.22))),
            hold_on_roof=args.bot_hold_on_roof,
            seek_ramps=args.bot_seek_ramps,
            use_approach=args.bot_approach,
            use_station=args.bot_station,
            lookahead_depth=args.bot_lookahead,
        )
        if scripted
        else None
    )
    explore_rng = np.random.default_rng(args.seed)
    keys = (
        KeyboardActionServer(
            port=args.keys_port,
            on_action=rt.stream.dispatch_action,
            frame_source=lambda: rt.stream.latest()[0].rgb,
        )
        if args.source == "keys"
        else None
    )
    if listener is not None:
        listener.start()
    if keys is not None:
        keys.start()
        print(f"keyboard page on http://127.0.0.1:{args.keys_port}", flush=True)
    record_start = time.monotonic()

    all_scr: list[np.ndarray] = []
    all_tel: list[np.ndarray] = []
    all_act: list[int] = []
    teacher_rows: list[tuple[bool, bool, tuple[bool, ...], int]] = []
    episode_summaries: list[dict[str, Any]] = []
    dropped = 0
    failure: BaseException | None = None
    try:
        episode = 0
        attempts = 0
        max_attempts = max(args.episodes * 3, args.episodes + 6)
        while episode < args.episodes and attempts < max_attempts:
            if keys is not None and keys.stop_requested.is_set():
                break
            attempts += 1
            if bot is not None:
                bot.reset()
            if keys is not None:
                if not keys.armed.is_set():
                    keys.set_status(state="READY: press W, A, S or D to start")
                    while not keys.armed.wait(0.2):
                        if keys.stop_requested.is_set():
                            break
                    if keys.stop_requested.is_set():
                        break
                keys.set_status(state="wait: new run starts", run_seconds=0.0)
            screen, telemetry, rgb = rt.wait_for_gameplay()
            if keys is not None:
                keys.begin_run()
            start_score = rt.read_hud(rgb).score
            route = "".join(state[0] for state in rt.last_navigation)
            # A run that does not start near score 0 was resumed after a pause (an offer card
            # opened in the middle of a run). Its frames are frozen during the countdown.
            resumed = start_score is not None and start_score > _FRESH_RUN_MAX_SCORE
            episode_scr: list[np.ndarray] = []
            episode_tel: list[np.ndarray] = []
            episode_act: list[int] = []
            episode_labels = []
            start = time.monotonic()
            next_tick = start
            steps = 0
            steps_since_action = 99

            while steps < args.max_steps:
                next_tick += rt.control_period
                timer_action = int(SubwayAction.NOOP)
                if bot is not None:
                    action = bot.act(rgb, is_jumping=rt._jump_timer > 0.0)
                    action_mask = rt.current_action_mask()
                    if not action_mask[action]:
                        action = int(SubwayAction.NOOP)
                    if args.source == "explore":
                        action = exploration_action(
                            action, action_mask, steps_since_action, explore_rng, rate=args.explore_rate
                        )
                    steps_since_action = 0 if action != SubwayAction.NOOP else steps_since_action + 1
                    rt.publish_scripted_overlay(
                        chosen_action=action,
                        current_lane=rt._tracked_lane,
                        tag="BOT rules" if args.source == "bot" else "BOT + random",
                        action_mask=action_mask,
                    )
                    rt.stream.dispatch_action(action)
                elif keys is not None:
                    # The key was sent to the game when it arrived; here only the label is stored.
                    pending = keys.pop_recent_action()
                    action_mask = rt.current_action_mask()
                    timer_action = pending if action_mask[pending] else int(SubwayAction.NOOP)
                    action = place_key_label(episode_act, pending, action_mask)
                    rt.publish_scripted_overlay(
                        chosen_action=timer_action,
                        current_lane=rt._tracked_lane,
                        tag="HUMAN keys",
                        action_mask=action_mask,
                    )
                    if steps % 5 == 0:
                        keys.set_status(
                            run_seconds=time.monotonic() - start,
                            minutes=(time.monotonic() - record_start) / 60.0,
                        )
                    if keys.stop_requested.is_set():
                        break
                else:
                    assert listener is not None
                    action = listener.pop_recent_action(max_age_seconds=max(0.18, rt.control_period * 3.0))

                snapshot = screen.copy()
                if args.perception_labels:
                    # The history runs at 30 Hz. Match the last image to the 60 Hz frame the detector saw.
                    newest = preprocess_observation(rgb, cfg.observation)
                    snapshot[-len(newest):] = newest
                    teacher = rt.last_feature_summary
                    if teacher is None:
                        raise RuntimeError("No detector output for the captured frame")
                    episode_labels.append((
                        teacher.visual_confident,
                        teacher.on_roof,
                        tuple(extent is not None for extent in teacher.ramp_extents),
                        -1 if teacher.roof_gap_depth is None else teacher.roof_gap_depth,
                    ))
                episode_scr.append(snapshot)
                episode_tel.append(telemetry.copy())
                episode_act.append(action)
                rt._apply_local_timers(timer_action if keys is not None else action, rt.control_period)

                sleep_seconds = next_tick - time.monotonic()
                if sleep_seconds > 0.0:
                    time.sleep(sleep_seconds)

                frame, screen = rt.stream.latest()
                rgb = frame.rgb
                if rt.detector.classify(rgb).state != SubwayScreenState.GAMEPLAY:
                    break
                telemetry = rt._encode_telemetry(rgb, screen_stack=screen)
                steps += 1

            if keys is not None:
                keys.end_run()
            survival = time.monotonic() - start
            trim = max(2, int(round(0.25 * args.control_hz)))
            if len(episode_scr) > trim + 4:
                episode_scr = episode_scr[:-trim]
                episode_tel = episode_tel[:-trim]
                episode_act = episode_act[:-trim]

            if resumed:
                dropped += 1
                print(f"[record attempt {attempts}] DROPPED resumed run (start_score={start_score}, route={route})", flush=True)
                continue
            if keys is not None and not any(episode_act):
                dropped += 1
                print(f"[record attempt {attempts}] DROPPED run with no key input (surv={survival:.2f}s)", flush=True)
                continue
            if survival < args.min_survival or not episode_scr:
                dropped += 1
                print(f"[record attempt {attempts}] DROPPED surv={survival:.2f}s (< {args.min_survival:.2f}s)", flush=True)
                continue

            episode += 1
            if keys is not None:
                keys.set_status(episodes=episode)
            all_scr.extend(episode_scr)
            all_tel.extend(episode_tel)
            all_act.extend(episode_act)
            teacher_rows.extend(episode_labels[:len(episode_act)])
            counts = {ACTION_NAMES[a]: int(sum(1 for x in episode_act if x == a)) for a in range(5)}
            episode_summaries.append({
                "episode": episode,
                "start_score": start_score,
                "route": route,
                "steps": len(episode_act),
                "survival_seconds": round(survival, 2),
                "actions": counts,
            })
            print(
                f"[record ep {episode:2d}/{args.episodes}] steps={len(episode_act):4d} "
                f"surv={survival:5.2f}s start_score={start_score} route={route} actions={counts}",
                flush=True,
            )
    except (Exception, KeyboardInterrupt) as error:
        # Keep what was recorded: the data of finished runs is saved below, then the error is raised.
        failure = error
        print(f"[record] stopped by {type(error).__name__}: {error}", flush=True)
    finally:
        if listener is not None:
            listener.stop()
        if keys is not None:
            keys.end_run()
            keys.set_status(state="saving, wait ...")
        rt.close()

    def finish_keys(message: str) -> None:
        if keys is not None:
            keys.set_status(state=message, final=True)
            time.sleep(1.5)
            keys.stop()

    if not all_scr:
        finish_keys("nothing was recorded")
        raise failure or RuntimeError("No demonstrations recorded.")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    screen_array = np.stack(all_scr, axis=0)
    telemetry_array = np.stack(all_tel, axis=0)
    action_array = np.asarray(all_act, dtype=np.int64)
    obs_meta = observation_metadata(cfg, args.control_hz)
    extra = {}
    if args.perception_labels:
        confident, roof, ramps, gaps = zip(*teacher_rows)
        extra = {
            "visual_confident": np.asarray(confident, dtype=bool),
            "on_roof": np.asarray(roof, dtype=bool),
            "ramp_visible": np.asarray(ramps, dtype=bool),
            "roof_gap_depth": np.asarray(gaps, dtype=np.int16),
            "label_source": np.asarray("lane_detector_v1"),
        }
    np.savez_compressed(
        out_path,
        screens=screen_array,
        telemetry=telemetry_array,
        actions=action_array,
        observation_meta=np.asarray(json.dumps(obs_meta)),
        **extra,
    )
    summary = {
        "dataset_path": str(out_path),
        "engine": "dawn_rl_native_60hz_10hz",
        **obs_meta,
        "source": args.source,
        "kept_episodes": len(episode_summaries),
        "dropped_episodes": dropped,
        "total_transitions": int(len(action_array)),
        "action_counts": {ACTION_NAMES[a]: int((action_array == a).sum()) for a in range(5)},
        "episodes": episode_summaries,
    }
    out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    stopped = "" if failure is None else f" (stopped by an error: {type(failure).__name__})"
    finish_keys(f"SAVED {len(episode_summaries)} runs{stopped}. You can close this page.")
    if failure is not None:
        raise failure
    return 0


def _cmd_bc(args: argparse.Namespace) -> int:
    result = train_dawn_bc(
        args.datasets,
        output_checkpoint=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        horizontal_flip_aug=not args.no_hflip,
        device=args.device,
        seed=args.seed,
        progress_path=args.progress or Path(args.output).with_suffix(".progress.jsonl"),
    )
    print(json.dumps(result, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args.config)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    experience_dir = Path(args.experience_dir) if args.experience_dir else None
    if not 0 <= args.explore_epsilon <= 1:
        raise ValueError("--explore-epsilon must be between 0 and 1")

    ppo_cfg = SubwayPPOConfig(
        learning_rate=args.learning_rate,
        critic_learning_rate=args.critic_learning_rate,
        gamma=args.gamma,
        entropy_coef=args.entropy_coef,
        epochs=args.epochs,
        minibatch_size=args.minibatch_size,
        target_kl=args.target_kl,
    )
    if args.resume:
        learner = SubwayPPOLearner.from_checkpoint(args.resume, config=ppo_cfg, device=args.device)
    else:
        learner = SubwayPPOLearner(SubwayImpalaActorCritic(SubwayPolicyConfig()), config=ppo_cfg, device=args.device)

    live_obs_meta = observation_metadata(cfg, args.control_hz)
    if args.resume:
        _validate_checkpoint_observation(learner.observation_metadata, live_obs_meta)
    learner.observation_metadata = live_obs_meta
    if args.critic_pretrain:
        pretrain = pretrain_critic(learner, args.critic_pretrain, cfg.reward, epochs=args.critic_pretrain_epochs, seed=args.seed)
        with (run_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(pretrain) + "\n")
        print(f"[critic pretrain] {json.dumps(pretrain)}", flush=True)

    overlay = SubwayOverlayClient(enabled=not args.no_overlay)
    rt = SubwayLiveRuntime(
        cfg,
        control_hz=args.control_hz,
        vision_path=args.vision_path,
        overlay=overlay,
    )
    rt.start()
    events_path = run_dir / "events.jsonl"
    survivals: list[float] = []
    episode_number = 0
    explore_rng = np.random.default_rng(args.seed)

    try:
        for update_number in range(1, args.max_updates + 1):
            rollout = TransitionBuffer()
            learner.model.eval()
            while len(rollout) < args.rollout_steps:
                screen, telemetry, _ = rt.wait_for_gameplay()
                episode = TransitionBuffer()
                episode_start = time.monotonic()
                next_tick = episode_start
                episode_steps = 0
                episode_counts = {ACTION_NAMES[a]: 0 for a in range(5)}
                episode_stumbles = 0
                experience_origin = rt.last_observation_captured_at
                observation_captured_at = experience_origin
                experience_times: list[float] = []
                experience_on_roof: list[bool] = []
                experience_ramps: list[list[bool]] = []
                experience_gaps: list[int] = []

                while True:
                    next_tick += rt.control_period
                    if experience_dir is not None:
                        assert observation_captured_at is not None and experience_origin is not None
                        assert rt.last_feature_summary is not None
                        summary = rt.last_feature_summary
                        experience_times.append(observation_captured_at - experience_origin)
                        experience_on_roof.append(bool(summary.on_roof))
                        experience_ramps.append([extent is not None for extent in summary.ramp_extents])
                        experience_gaps.append(-1 if summary.roof_gap_depth is None else int(summary.roof_gap_depth))
                    current_lane = rt._tracked_lane
                    action_mask = rt.current_action_mask()
                    action, log_prob, value, probs = _policy_decision(
                        learner.model,
                        screen,
                        telemetry,
                        action_mask,
                        device=learner.device,
                        explore_epsilon=args.explore_epsilon,
                        explore_rng=explore_rng,
                        explore_allowed=exploration_is_safe(telemetry),
                    )
                    rt.publish_overlay(
                        action_probs=probs,
                        current_lane=current_lane,
                        chosen_action=action,
                        value_estimate=value,
                        tag=f"PPO v{learner.counters['policy_version']:04d}",
                        action_mask=action_mask,
                    )

                    rt.stream.dispatch_action(action)
                    rt._apply_local_timers(action, rt.control_period)

                    sleep_seconds = next_tick - time.monotonic()
                    if sleep_seconds > 0.0:
                        time.sleep(sleep_seconds)

                    frame, next_screen = rt.stream.latest()
                    final_reading = rt.detector.classify(frame.rgb)
                    crashed = final_reading.state != SubwayScreenState.GAMEPLAY
                    coin_delta = 0
                    if not crashed:
                        _, coin_delta = rt.hud_step(frame.rgb)
                    episode_steps += 1
                    episode_counts[ACTION_NAMES[action]] += 1
                    truncated = not crashed and episode_steps >= args.max_episode_steps
                    reward = rt._step_reward(action, episode_steps, False)
                    reward += compute_coin_reward(cfg.reward, coin_delta)

                    next_telemetry: np.ndarray | None = None
                    next_value = 0.0
                    if not crashed:
                        next_telemetry = rt._encode_telemetry(frame.rgb, screen_stack=next_screen)
                        if rt.stumble.update(rt.last_guard_close):
                            episode_stumbles += 1
                            reward += cfg.reward.stumble_penalty
                        reward += rt.take_roof_reward()
                        if truncated:
                            next_value = _bootstrap_value(
                                learner.model,
                                next_screen,
                                next_telemetry,
                                device=learner.device,
                            )

                    episode.append(
                        screen=screen,
                        telemetry=telemetry,
                        action=action,
                        log_prob=log_prob,
                        value=value,
                        reward=reward,
                        terminated=False,
                        truncated=truncated,
                        next_value=next_value,
                        action_mask=action_mask,
                    )
                    if not crashed and next_telemetry is not None:
                        screen, telemetry = next_screen, next_telemetry
                        if experience_dir is not None:
                            observation_captured_at = frame.captured_at

                    if crashed or truncated:
                        survival = time.monotonic() - episode_start
                        if experience_dir is not None:
                            assert experience_origin is not None
                            save_episode(
                                experience_dir,
                                screens=episode.screens,
                                telemetry=episode.telemetry,
                                requested_actions=episode.actions,
                                action_masks=episode.action_masks,
                                old_log_probs=episode.old_log_probs,
                                values=episode.values,
                                rewards_before_crash_attribution=episode.rewards,
                                observation_times_seconds=experience_times,
                                final_elapsed_seconds=frame.captured_at - experience_origin,
                                final_next_screen=next_screen,
                                termination_reason=final_reading.state.value if crashed else "safety_truncation",
                                final_screen_state=final_reading.state.value,
                                crash_backdate_steps=args.crash_backdate_steps,
                                control_hz=args.control_hz,
                                policy_version=learner.counters["policy_version"],
                                observation_metadata=live_obs_meta,
                                start_context=(
                                    "from_results" if SubwayScreenState.RESULTS.value in rt.last_navigation
                                    else "unverified"
                                ),
                                on_roof=experience_on_roof,
                                ramp_visible=experience_ramps,
                                roof_gap_depth=experience_gaps,
                            )
                        if crashed:
                            episode.apply_crash_backdate(args.crash_backdate_steps, cfg.reward.crash_penalty)
                        rollout.extend(episode)
                        episode_number += 1
                        survivals.append(survival)
                        median_10 = statistics.median(survivals[-10:])
                        best = max(survivals)
                        score = rt.hud_tracker.last_score
                        coins = rt.hud_tracker.last_coins
                        roof_entries = rt.roof.entries
                        roof_seconds = rt.roof.steps * rt.control_period
                        record = {
                            "event": "episode",
                            "episode": episode_number,
                            "outcome": "crash" if crashed else "safety_truncation",
                            "steps": episode_steps,
                            "training_steps": len(episode),
                            "survival_seconds": round(survival, 2),
                            "return": round(float(sum(episode.rewards)), 3),
                            "score": score,
                            "coins": coins,
                            "stumbles": episode_stumbles,
                            "roof_entries": roof_entries,
                            "roof_seconds": round(roof_seconds, 1),
                            "med10_survival": round(median_10, 2),
                            "best_survival": round(best, 2),
                            "actions": episode_counts,
                        }
                        with events_path.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(record) + "\n")
                        print(
                            f"[ep {episode_number:4d} | upd {update_number:2d}] steps={episode_steps:4d} "
                            f"surv={survival:5.2f}s ret={record['return']:6.2f} "
                            f"med10={median_10:5.2f}s best={best:5.2f}s "
                            f"score={score} coins={coins} stumbles={episode_stumbles} "
                            f"roof={roof_entries}/{roof_seconds:.1f}s actions={episode_counts}",
                            flush=True,
                        )
                        if truncated:
                            rt.wait_for_game_over(timeout_seconds=cfg.control.reset_timeout_seconds)
                        break

            batch = SubwayRolloutBatch(
                screens=torch.as_tensor(np.stack(rollout.screens, axis=0), dtype=torch.uint8),
                telemetry=torch.as_tensor(np.stack(rollout.telemetry, axis=0), dtype=torch.float32),
                actions=torch.as_tensor(rollout.actions, dtype=torch.long),
                old_log_probs=torch.as_tensor(rollout.old_log_probs, dtype=torch.float32),
                values=torch.as_tensor(rollout.values, dtype=torch.float32),
                rewards=torch.as_tensor(rollout.rewards, dtype=torch.float32),
                terminated=torch.as_tensor(rollout.terminated, dtype=torch.bool),
                truncated=torch.as_tensor(rollout.truncated, dtype=torch.bool),
                next_values=torch.as_tensor(rollout.next_values, dtype=torch.float32),
                action_masks=torch.tensor(rollout.action_masks, dtype=torch.bool),
            )
            critic_only = update_number <= args.critic_warmup_updates
            if args.save_rollouts:
                # Exact on-policy evidence for offline critic and advantage analysis.
                np.savez_compressed(
                    run_dir / f"rollout-{update_number:04d}.npz",
                    screens=rollout.screens,
                    telemetry=rollout.telemetry,
                    actions=rollout.actions,
                    old_log_probs=rollout.old_log_probs,
                    values=rollout.values,
                    rewards=rollout.rewards,
                    terminated=rollout.terminated,
                    truncated=rollout.truncated,
                    next_values=rollout.next_values,
                    action_masks=rollout.action_masks,
                )
            stats = learner.update(batch, seed=args.seed, critic_only=critic_only)
            checkpoint = learner.save(run_dir / f"checkpoint-policy-{stats['policy_version']:04d}.pt")
            stats["event"] = "ppo_update"
            stats["checkpoint"] = str(checkpoint)
            stats["stream"] = rt.stream.diagnostics()
            with events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(stats) + "\n")
            print(
                f"[PPO v{stats['policy_version']:04d}] n={stats['batch_size']} "
                f"critic_only={stats['critic_only']} epochs={stats['epochs_completed']} "
                f"ev={stats['explained_variance_before']:.3f} kl={stats['epoch_exact_kls'][-1]:.5f} "
                f"ent={stats['entropy']:.3f} hz={stats['stream']['observed_source_hz']}",
                flush=True,
            )
    finally:
        rt.close()
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = _load_cfg(args.config)
    model, raw = load_subway_checkpoint(args.checkpoint, device=args.device)
    _validate_checkpoint_observation(
        (raw.get("metadata") or {}).get("observation"),
        observation_metadata(cfg, args.control_hz),
    )
    model.eval()
    policy_version = int((raw.get("counters") or {}).get("policy_version", 0))
    overlay = SubwayOverlayClient(enabled=not args.no_overlay)
    rt = SubwayLiveRuntime(
        cfg,
        control_hz=args.control_hz,
        vision_path=args.vision_path,
        overlay=overlay,
    )
    rt.start()
    survivals: list[float] = []
    episodes_out: list[dict[str, Any]] = []
    try:
        for episode in range(1, args.episodes + 1):
            screen, telemetry, _ = rt.wait_for_gameplay()
            start = time.monotonic()
            next_tick = start
            steps = 0
            counts = {ACTION_NAMES[a]: 0 for a in range(5)}
            while True:
                next_tick += rt.control_period
                current_lane = rt._tracked_lane
                action_mask = rt.current_action_mask()
                action, _, value, probs = _policy_decision(
                    model,
                    screen,
                    telemetry,
                    action_mask,
                    device=args.device,
                    deterministic=args.deterministic,
                )
                rt.publish_overlay(
                    action_probs=probs,
                    current_lane=current_lane,
                    chosen_action=action,
                    value_estimate=value,
                    tag=f"EVAL v{policy_version:04d}",
                    action_mask=action_mask,
                )
                rt.stream.dispatch_action(action)
                rt._apply_local_timers(action, rt.control_period)
                counts[ACTION_NAMES[action]] += 1
                sleep_seconds = next_tick - time.monotonic()
                if sleep_seconds > 0.0:
                    time.sleep(sleep_seconds)
                frame, screen = rt.stream.latest()
                if rt.detector.classify(frame.rgb).state != SubwayScreenState.GAMEPLAY:
                    break
                rt.hud_step(frame.rgb)
                telemetry = rt._encode_telemetry(frame.rgb, screen_stack=screen)
                steps += 1
            survival = time.monotonic() - start
            survivals.append(survival)
            score = rt.hud_tracker.last_score
            coins = rt.hud_tracker.last_coins
            episodes_out.append({"episode": episode, "steps": steps, "survival_seconds": round(survival, 2), "score": score, "coins": coins, "actions": counts})
            print(f"[eval ep {episode}/{args.episodes}] steps={steps:4d} surv={survival:5.2f}s score={score} coins={coins} actions={counts}", flush=True)
    finally:
        rt.close()

    print(json.dumps({
        "episodes": episodes_out,
        "median_survival_seconds": round(statistics.median(survivals), 2) if survivals else 0.0,
        "mean_survival_seconds": round(statistics.mean(survivals), 2) if survivals else 0.0,
        "max_survival_seconds": round(max(survivals), 2) if survivals else 0.0,
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Native 60 Hz stream / 10 Hz Dawn-RL Subway Surfers engine")
    sub = parser.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("check", help="Verify gRPC stream, feature extraction, and IMPALA inference latency.")
    p_chk.add_argument("--config", default=None)
    p_chk.add_argument("--control-hz", type=float, default=10.0)
    p_chk.add_argument("--device", default="cpu")
    p_chk.set_defaults(func=_cmd_check)

    p_rec = sub.add_parser("record", help="Record live demos from human or bot control.")
    p_rec.add_argument("--config", default=None)
    p_rec.add_argument("--bot-hold-on-roof", action="store_true", help="Do nothing while the bot is on a ramp or train roof")
    p_rec.add_argument("--bot-seek-ramps", action="store_true", help="Prefer a reachable ramp as an escape route")
    p_rec.add_argument("--bot-approach", action="store_true", help="Use recent depth history to leave approaching-train lanes earlier")
    p_rec.add_argument("--bot-station", action="store_true", help="Try station-lane entry by jump plus air lane change")
    p_rec.add_argument("--bot-lookahead", type=int, default=2)
    p_rec.add_argument("--perception-labels", action="store_true", help="Save aligned weak detector labels for Objective A")
    p_rec.add_argument("--explore-rate", type=float, default=0.08,
                       help="explore: chance per quiet step of a random legal action")
    p_rec.add_argument("--seed", type=int, default=0)
    p_rec.add_argument("--source", choices=["human", "bot", "keys", "explore"], default="bot",
                       help="keys: a person plays with the arrow keys on a local page; human: real touch screen only; "
                            "explore: the bot plus random legal actions, for action-reader data")
    p_rec.add_argument("--keys-port", type=int, default=8778)
    p_rec.add_argument("--output", default="artifacts/subway-dawn-demos/demos_10hz.npz")
    p_rec.add_argument("--episodes", type=int, default=15)
    p_rec.add_argument("--min-survival", type=float, default=5.0)
    p_rec.add_argument("--max-steps", type=int, default=2400)
    p_rec.add_argument("--control-hz", type=float, default=10.0)
    p_rec.add_argument("--serial", default="emulator-5554")
    p_rec.add_argument("--no-overlay", action="store_true")
    p_rec.add_argument("--vision-path", default=DEFAULT_VISION_PATH, help="debug picture for the dashboard; empty to disable")
    p_rec.set_defaults(func=_cmd_record)

    p_bc = sub.add_parser("bc", help="Behavior-clone SubwayImpalaActorCritic from .npz demos.")
    p_bc.add_argument("--datasets", nargs="+", required=True)
    p_bc.add_argument("--output", default="artifacts/subway-dawn-bc/checkpoint-bc.pt")
    p_bc.add_argument("--epochs", type=int, default=35)
    p_bc.add_argument("--batch-size", type=int, default=64)
    p_bc.add_argument("--learning-rate", type=float, default=1e-3)
    p_bc.add_argument("--no-hflip", action="store_true")
    p_bc.add_argument("--progress", default=None, help="per-epoch metrics file; default <output>.progress.jsonl")
    p_bc.add_argument("--device", default="cpu")
    p_bc.add_argument("--seed", type=int, default=0)
    p_bc.set_defaults(func=_cmd_bc)

    p_tr = sub.add_parser("train", help="Run native live PPO post-training on Android.")
    p_tr.add_argument("--config", default=None)
    p_tr.add_argument("--run-dir", default="artifacts/subway-dawn-ppo-001")
    p_tr.add_argument("--resume", default=None)
    p_tr.add_argument("--max-updates", type=int, default=20)
    p_tr.add_argument("--rollout-steps", type=int, default=512)
    p_tr.add_argument("--max-episode-steps", type=int, default=3000)
    p_tr.add_argument("--crash-backdate-steps", type=int, default=2)
    p_tr.add_argument("--critic-warmup-updates", type=int, default=3)
    p_tr.add_argument("--critic-pretrain", nargs="*", default=[],
                      help="recorded datasets of the start policy; the critic is fitted to their returns before PPO")
    p_tr.add_argument("--critic-pretrain-epochs", type=int, default=4)
    p_tr.add_argument("--save-rollouts", action="store_true", help="Save every on-policy batch for offline analysis")
    p_tr.add_argument("--experience-dir", default=None, help="Save immutable completed episodes for offline experience training")
    p_tr.add_argument("--control-hz", type=float, default=10.0)
    p_tr.add_argument("--learning-rate", type=float, default=1e-4)
    p_tr.add_argument("--critic-learning-rate", type=float, default=2e-3)
    p_tr.add_argument("--gamma", type=float, default=0.90)
    p_tr.add_argument("--entropy-coef", type=float, default=0.001)
    p_tr.add_argument("--explore-epsilon", type=float, default=0.0, help="Uniform legal-action share mixed into the behaviour policy")
    p_tr.add_argument("--epochs", type=int, default=4)
    p_tr.add_argument("--minibatch-size", type=int, default=64)
    p_tr.add_argument("--target-kl", type=float, default=0.02)
    p_tr.add_argument("--no-overlay", action="store_true")
    p_tr.add_argument("--vision-path", default=DEFAULT_VISION_PATH, help="debug picture for the dashboard; empty to disable")
    p_tr.add_argument("--device", default="cpu")
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.set_defaults(func=_cmd_train)

    p_ev = sub.add_parser("eval", help="Evaluate a native Dawn-RL checkpoint live.")
    p_ev.add_argument("--config", default=None)
    p_ev.add_argument("--checkpoint", required=True)
    p_ev.add_argument("--episodes", type=int, default=5)
    p_ev.add_argument("--control-hz", type=float, default=10.0)
    p_ev.add_argument("--deterministic", action="store_true")
    p_ev.add_argument("--no-overlay", action="store_true")
    p_ev.add_argument("--vision-path", default=DEFAULT_VISION_PATH, help="debug picture for the dashboard; empty to disable")
    p_ev.add_argument("--device", default="cpu")
    p_ev.set_defaults(func=_cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
