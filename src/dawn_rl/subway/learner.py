"""Pure PyTorch Behavior Cloning and Exact-KL PPO learner for the Dawn-RL Subway engine."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.distributions import Categorical

from .env import ACTION_NAMES
from .features import CELL_CHANNELS, NUM_DEPTH_BINS, NUM_LANES, SINGLE_STEP_FEATURE_DIM
from .policy import (
    CRITIC_STATE_PREFIXES,
    SubwayImpalaActorCritic,
    SubwayPolicyConfig,
    load_subway_checkpoint,
    save_subway_checkpoint,
)

# Horizontal mirror swap: NOOP->NOOP, LEFT<->RIGHT, JUMP->JUMP, ROLL->ROLL
_HFLIP_ACT = np.array([0, 2, 1, 3, 4], dtype=np.int64)


def flip_telemetry_horizontal(tel: np.ndarray) -> np.ndarray:
    """Mirror an (N, 83) 3-lane telemetry array left-to-right (swap lanes 0 <-> 2 and LEFT <-> RIGHT)."""
    out = tel.copy()
    # Swap lane_L (idx 0) <-> lane_R (idx 2)
    out[:, 0], out[:, 2] = tel[:, 2], tel[:, 0]
    # Swap 3x6x4 grid lane 0 <-> lane 2
    grid = tel[:, 6 : 6 + NUM_LANES * NUM_DEPTH_BINS * CELL_CHANNELS].reshape(-1, NUM_LANES, NUM_DEPTH_BINS, CELL_CHANNELS)
    flipped_grid = grid[:, [2, 1, 0], :, :].reshape(-1, NUM_LANES * NUM_DEPTH_BINS * CELL_CHANNELS)
    out[:, 6 : 6 + flipped_grid.shape[1]] = flipped_grid
    # Swap previous action one-hot LEFT (offset+1) <-> RIGHT (offset+2)
    act_off = 6 + flipped_grid.shape[1]
    out[:, act_off + 1], out[:, act_off + 2] = tel[:, act_off + 2], tel[:, act_off + 1]
    return out


@dataclass(frozen=True)
class SubwayPPOConfig:
    learning_rate: float = 1.0e-4
    critic_learning_rate: float = 2e-3
    # About 1 s of look-ahead at 10 Hz. Longer horizons made the return unpredictable:
    # held-out explained variance 0.21 at 0.90, 0.13 at 0.95, 0.00 at 0.99 (offline, bot demos).
    gamma: float = 0.90
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = False
    entropy_coef: float = 0.001
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatch_size: int = 64
    target_kl: float | None = 0.02
    normalize_advantages: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SubwayRolloutBatch:
    screens: Tensor                # [N, 12, 120, 84] uint8 on CPU
    telemetry: Tensor              # [N, 83] float32 on CPU
    actions: Tensor                # [N] int64 on CPU
    old_log_probs: Tensor          # [N] float32 on CPU
    values: Tensor                 # [N] float32 on CPU
    rewards: Tensor                # [N] float32 on CPU
    terminated: Tensor             # [N] bool on CPU
    truncated: Tensor              # [N] bool on CPU
    next_values: Tensor            # [N] float32 on CPU
    action_masks: Tensor | None = None  # optional [N, 5] bool lane-boundary mask on CPU


class SubwayPPOLearner:
    """Exact-KL PyTorch PPO learner for SubwayImpalaActorCritic (zero SB3 dependency)."""

    def __init__(
        self,
        model: SubwayImpalaActorCritic,
        config: SubwayPPOConfig | None = None,
        *,
        device: str | torch.device = "cpu",
        counters: dict[str, int] | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.config = config or SubwayPPOConfig()
        critic_ids = {id(p) for p in self.model.critic_parameters()}
        actor_params = [p for p in self.model.parameters() if id(p) not in critic_ids]
        critic_params = self.model.critic_parameters()
        self.optimizer = torch.optim.Adam(
            [
                {"params": actor_params, "lr": self.config.learning_rate},
                {"params": critic_params, "lr": self.config.critic_learning_rate},
            ],
            eps=1e-5,
            weight_decay=0.0,
        )
        self.counters: dict[str, int] = dict(
            counters or {"policy_version": 0, "optimizer_steps": 0, "transitions_processed": 0}
        )
        self.observation_metadata: dict[str, Any] | None = None

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        config: SubwayPPOConfig | None = None,
        *,
        device: str | torch.device = "cpu",
        load_optimizer: bool = True,
        fresh_critic: bool = False,
    ) -> SubwayPPOLearner:
        """Load a checkpoint. A BC checkpoint has no trained critic, so it always gets a new one."""
        source = (torch.load(Path(path), map_location="cpu", weights_only=False).get("metadata") or {}).get("source")
        fresh_critic = fresh_critic or source == "dawn_bc"
        model, raw = load_subway_checkpoint(path, device=device, fresh_critic=fresh_critic)
        learner = cls(model, config=config, device=device, counters=raw.get("counters"))
        checkpoint_metadata = raw.get("metadata") or {}
        observation_metadata = checkpoint_metadata.get("observation")
        if observation_metadata is not None:
            learner.observation_metadata = dict(observation_metadata)
        is_bc = checkpoint_metadata.get("source") == "dawn_bc"
        # NEVER load BC Adam state (which lacks value_head moments and carries BC weight_decay)
        if load_optimizer and not is_bc and not fresh_critic and "optimizer_state" in raw:
            try:
                learner.optimizer.load_state_dict(raw["optimizer_state"])
                learner.optimizer.param_groups[0]["lr"] = learner.config.learning_rate
                if len(learner.optimizer.param_groups) > 1:
                    learner.optimizer.param_groups[1]["lr"] = learner.config.critic_learning_rate
            except ValueError:
                pass
        return learner

    def _compute_gae(self, batch: SubwayRolloutBatch) -> tuple[Tensor, Tensor]:
        n = int(batch.rewards.shape[0])
        adv = torch.zeros(n, dtype=torch.float32)
        last_gae = 0.0
        gamma = self.config.gamma
        lam = self.config.gae_lambda
        for t in reversed(range(n)):
            done = bool(batch.terminated[t].item() or batch.truncated[t].item())
            nonterminal = 0.0 if batch.terminated[t].item() else 1.0
            next_val = float(batch.next_values[t].item()) if (done or t == n - 1) else float(batch.values[t + 1].item())
            delta = float(batch.rewards[t].item()) + gamma * next_val * nonterminal - float(batch.values[t].item())
            last_gae = delta + gamma * lam * (0.0 if done else 1.0) * last_gae
            adv[t] = last_gae
        returns = adv + batch.values
        return adv, returns

    def update(self, batch: SubwayRolloutBatch, *, seed: int = 0, critic_only: bool = False) -> dict[str, Any]:
        cfg = self.config
        n = int(batch.rewards.shape[0])
        if n < 2:
            raise ValueError("Rollout batch must contain at least 2 transitions")

        advantages, returns = self._compute_gae(batch)
        y_var = float(torch.var(returns).item())
        ev_before = float(1.0 - torch.var(returns - batch.values).item() / max(y_var, 1e-8)) if y_var > 1e-8 else 0.0

        if cfg.normalize_advantages and n > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        # Freeze pre-update logits for exact epoch categorical KL (respecting lane action masks)
        self.model.eval()
        pre_logits_list: list[Tensor] = []
        with torch.no_grad():
            for s in range(0, n, cfg.minibatch_size):
                scr = batch.screens[s : s + cfg.minibatch_size].to(self.device)
                tel = batch.telemetry[s : s + cfg.minibatch_size].to(self.device)
                lg, _ = self.model(scr, tel)
                if batch.action_masks is not None:
                    msk = batch.action_masks[s : s + cfg.minibatch_size].to(self.device)
                    lg = lg.masked_fill(~msk.bool(), -1e9)
                pre_logits_list.append(lg.detach().cpu())
        pre_logits = torch.cat(pre_logits_list, dim=0)
        pre_dist = Categorical(logits=pre_logits)

        gen = torch.Generator().manual_seed(seed + self.counters["policy_version"])
        self.model.train()

        epoch_kls: list[float] = []
        early_stop_epoch: int | None = None
        rolled_back = False
        pg_losses: list[float] = []
        v_losses: list[float] = []
        ents: list[float] = []
        clips: list[float] = []
        critic_params = self.model.critic_parameters()
        critic_ids = {id(p) for p in critic_params}
        actor_params = [p for p in self.model.parameters() if id(p) not in critic_ids]

        for ep in range(cfg.epochs):
            # Snapshot weights before epoch so an excessive KL overshoot can cleanly roll back
            snap_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            perm = torch.randperm(n, generator=gen)
            mb_stopped = False
            for s in range(0, n, cfg.minibatch_size):
                idx = perm[s : s + cfg.minibatch_size]
                scr = batch.screens[idx].to(self.device)
                tel = batch.telemetry[idx].to(self.device)
                act = batch.actions[idx].to(self.device)
                old_lp = batch.old_log_probs[idx].to(self.device)
                old_val = batch.values[idx].to(self.device)
                mb_adv = advantages[idx].to(self.device)
                mb_ret = returns[idx].to(self.device)
                mb_mask = batch.action_masks[idx].to(self.device) if batch.action_masks is not None else None

                _, new_lp, entropy, new_val = self.model.get_action_and_value(
                    scr, tel, action=act, action_mask=mb_mask
                )
                log_ratio = new_lp - old_lp
                ratio = log_ratio.exp()

                if cfg.clip_vloss:
                    v_unclipped = (new_val - mb_ret) ** 2
                    v_clipped = (old_val + torch.clamp(new_val - old_val, -cfg.clip_coef, cfg.clip_coef) - mb_ret) ** 2
                    v_loss = 0.5 * torch.max(v_unclipped, v_clipped).mean()
                else:
                    v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()

                if critic_only:
                    pg_loss = torch.zeros((), device=self.device)
                    ent_mean = entropy.mean()
                    loss = v_loss
                else:
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()
                    ent_mean = entropy.mean()
                    loss = pg_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent_mean

                self.optimizer.zero_grad()
                loss.backward()
                # Clip actor and critic gradients independently so critic never crushes actor updates!
                if not critic_only:
                    torch.nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm)
                self.optimizer.step()
                self.counters["optimizer_steps"] += 1

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                ents.append(float(ent_mean.item()))
                clips.append(float(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()))

                # Minibatch approx-KL guard stops mid-epoch runaway immediately
                if not critic_only and cfg.target_kl is not None:
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().detach().item())
                    if approx_kl > 1.5 * cfg.target_kl:
                        mb_stopped = True
                        break

            # Measure exact categorical KL across the full batch at epoch end
            self.model.eval()
            post_logits_list: list[Tensor] = []
            with torch.no_grad():
                for s in range(0, n, cfg.minibatch_size):
                    scr = batch.screens[s : s + cfg.minibatch_size].to(self.device)
                    tel = batch.telemetry[s : s + cfg.minibatch_size].to(self.device)
                    lg, _ = self.model(scr, tel)
                    if batch.action_masks is not None:
                        msk = batch.action_masks[s : s + cfg.minibatch_size].to(self.device)
                        lg = lg.masked_fill(~msk.bool(), -1e9)
                    post_logits_list.append(lg.detach().cpu())
            post_dist = Categorical(logits=torch.cat(post_logits_list, dim=0))
            exact_kl = float(torch.distributions.kl_divergence(pre_dist, post_dist).mean().item())
            epoch_kls.append(round(exact_kl, 6))
            self.model.train()

            if not critic_only and cfg.target_kl is not None and (exact_kl > cfg.target_kl or mb_stopped):
                # Revert actor weights if an epoch overshot > 1.5x target_kl after epoch 1
                if ep > 0 and exact_kl > 1.5 * cfg.target_kl:
                    for k, v in snap_state.items():
                        if not k.startswith(CRITIC_STATE_PREFIXES):
                            self.model.state_dict()[k].copy_(v)
                    rolled_back = True
                early_stop_epoch = ep + 1
                break

        self.model.eval()
        self.counters["policy_version"] += 1
        self.counters["transitions_processed"] += n
        return {
            "policy_version": self.counters["policy_version"],
            "critic_only": critic_only,
            "optimizer_steps": self.counters["optimizer_steps"],
            "transitions_processed": self.counters["transitions_processed"],
            "batch_size": n,
            "epochs_completed": len(epoch_kls),
            "epoch_exact_kls": epoch_kls,
            "early_stop_epoch": early_stop_epoch,
            "rolled_back": rolled_back,
            "explained_variance_before": round(ev_before, 4),
            "policy_loss": round(float(np.mean(pg_losses)), 5) if pg_losses else 0.0,
            "value_loss": round(float(np.mean(v_losses)), 5) if v_losses else 0.0,
            "entropy": round(float(np.mean(ents)), 4) if ents else 0.0,
            "clip_fraction": round(float(np.mean(clips)), 4) if clips else 0.0,
        }

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> Path:
        checkpoint_metadata = {"ppo_config": self.config.to_dict(), **(metadata or {})}
        if self.observation_metadata is not None:
            checkpoint_metadata.setdefault("observation", self.observation_metadata)
        return save_subway_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            counters=self.counters,
            metadata=checkpoint_metadata,
        )


@dataclass(frozen=True)
class _BCDataset:
    path: Path
    screens: np.ndarray
    telemetry: np.ndarray
    actions: np.ndarray
    observation: dict[str, Any] | None
    episode_steps: list[int]
    episode_ids: list[int | str]


def _validated_episode_steps(raw: Any, *, source: str, action_rows: int) -> list[int]:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise ValueError(f"Episode steps in {source} must be a one-dimensional array")
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"Episode steps in {source} must be a non-empty list")
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0
        for value in raw
    ):
        raise ValueError(f"Episode steps in {source} must be strictly positive integers")
    steps = [int(value) for value in raw]
    if sum(steps) != action_rows:
        raise ValueError(f"Episode steps in {source} sum to {sum(steps)}, expected {action_rows} action rows")
    return steps


def _load_bc_dataset(path: Path) -> _BCDataset:
    with np.load(path, allow_pickle=False) as data:
        if "actions" not in data:
            raise ValueError(f"BC dataset has no actions array: {path}")
        actions = np.asarray(data["actions"])
        if actions.ndim != 1 or not np.issubdtype(actions.dtype, np.integer):
            raise ValueError(f"BC actions must be a one-dimensional integer array: {path}")
        if np.any((actions < 0) | (actions >= len(ACTION_NAMES))):
            raise ValueError(f"BC actions contain labels outside 0..{len(ACTION_NAMES) - 1}: {path}")

        if "screens" in data:
            screens = np.asarray(data["screens"])
        elif "obs" in data:
            screens = np.asarray(data["obs"])
        else:
            raise ValueError(f"BC dataset has no screens or obs array: {path}")
        if screens.ndim != 4 or any(size <= 0 for size in screens.shape) or screens.shape[1] % 3 != 0:
            raise ValueError(f"BC screens must have shape (N, 3*frames, H, W): {path}")
        if screens.dtype != np.uint8:
            raise ValueError(f"BC screens must contain uint8 pixels: {path}")
        if len(actions) != len(screens):
            raise ValueError(f"BC screen/telemetry/action rows do not match in {path}")

        if "telemetry" in data:
            telemetry = np.asarray(data["telemetry"])
        else:
            telemetry = np.zeros((len(screens), SINGLE_STEP_FEATURE_DIM), dtype=np.float32)
        if telemetry.ndim != 2 or telemetry.shape[1] <= 0:
            raise ValueError(f"BC telemetry must have shape (N, features): {path}")
        if len(telemetry) != len(screens):
            raise ValueError(f"BC screen/telemetry/action rows do not match in {path}")
        telemetry = telemetry.astype(np.float32, copy=False)
        if not np.isfinite(telemetry).all():
            raise ValueError(f"BC telemetry must contain only finite values: {path}")

        observation: dict[str, Any] | None = None
        if "observation_meta" in data:
            raw_meta = data["observation_meta"]
            if raw_meta.size != 1:
                raise ValueError(f"Observation metadata must be one JSON value: {path}")
            meta_text = str(raw_meta.item() if raw_meta.ndim == 0 else raw_meta.reshape(-1)[0])
            try:
                observation = json.loads(meta_text)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid observation metadata in BC dataset: {path}") from error
            if not isinstance(observation, dict):
                raise ValueError(f"Observation metadata must be a JSON object: {path}")
            for key, size in zip(("frame_stack", "obs_height", "obs_width"), (screens.shape[1] // 3, *screens.shape[2:])):
                if key in observation and observation[key] != size:
                    raise ValueError(f"BC observation metadata {key} does not match screens: {path}")
        embedded_raw = data["episode_steps"] if "episode_steps" in data else None

    summary_path = path.with_suffix(".json")
    sidecar_steps: list[int] | None = None
    episode_ids: list[int | str] = []
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid BC episode summary: {summary_path}") from error
        if not isinstance(summary, dict) or not isinstance(summary.get("episodes"), list):
            raise ValueError(f"BC episode summary must contain an episodes list: {summary_path}")
        raw_episodes = summary["episodes"]
        sidecar_steps = _validated_episode_steps(
            [episode.get("steps") if isinstance(episode, dict) else None for episode in raw_episodes],
            source=str(summary_path),
            action_rows=len(actions),
        )
        episode_ids = [episode.get("episode", i) for i, episode in enumerate(raw_episodes, 1)]
        if any(type(key) not in (int, str) or not str(key).strip() for key in episode_ids):
            raise ValueError(f"Invalid BC episode ID in {summary_path}")
        if len(set(map(str, episode_ids))) != len(episode_ids):
            raise ValueError(f"Duplicate BC episode ID in {summary_path}")

    embedded_steps = (
        _validated_episode_steps(embedded_raw, source=str(path), action_rows=len(actions))
        if embedded_raw is not None
        else None
    )
    if sidecar_steps is not None and embedded_steps is not None and sidecar_steps != embedded_steps:
        raise ValueError(f"Embedded and sidecar episode steps do not match in {path}")
    episode_steps = sidecar_steps or embedded_steps or [len(actions)]
    if not episode_ids:
        episode_ids = list(range(1, len(episode_steps) + 1))
    return _BCDataset(
        path=path,
        screens=screens,
        telemetry=telemetry,
        actions=actions.astype(np.int64, copy=False),
        observation=observation,
        episode_steps=episode_steps,
        episode_ids=episode_ids,
    )


def _bc_dataset_digest(dataset: _BCDataset) -> str:
    digest = hashlib.sha256()
    for array in (dataset.screens, dataset.telemetry, dataset.actions):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def train_dawn_bc(
    dataset_paths: list[str | Path],
    *,
    output_checkpoint: str | Path,
    policy_config: SubwayPolicyConfig | None = None,
    epochs: int = 35,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    horizontal_flip_aug: bool = True,
    device: str = "cpu",
    seed: int = 0,
    progress_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train BC on whole-episode splits; validation rows are never augmented.

    A sidecar supplies recorder episode lengths. Embedded `episode_steps` are also accepted.
    Without either source, each file is one indivisible legacy episode.
    With `progress_path`, one JSON line of metrics is appended after each epoch.
    """
    if not dataset_paths:
        raise ValueError("BC requires at least one dataset")
    if epochs < 1 or batch_size < 1:
        raise ValueError("BC epochs and batch_size must be positive")
    if progress_path is not None:
        Path(progress_path).parent.mkdir(parents=True, exist_ok=True)
        Path(progress_path).write_text("", encoding="utf-8")
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    datasets: list[_BCDataset] = []
    seen_paths: dict[Path, Path] = {}
    seen_digests: dict[str, Path] = {}
    for raw_path in dataset_paths:
        path = Path(raw_path)
        resolved = path.resolve()
        if resolved in seen_paths:
            raise ValueError(f"Duplicate BC dataset path: {path} and {seen_paths[resolved]}")
        seen_paths[resolved] = path
        dataset = _load_bc_dataset(path)
        digest = _bc_dataset_digest(dataset)
        if digest in seen_digests:
            raise ValueError(f"Duplicate BC dataset content: {path} and {seen_digests[digest]}")
        seen_digests[digest] = path
        datasets.append(dataset)

    observation_metadata: dict[str, Any] | None = datasets[0].observation
    screen_shape = datasets[0].screens.shape[1:]
    telemetry_dim = datasets[0].telemetry.shape[1]
    for dataset in datasets[1:]:
        if dataset.observation != observation_metadata:
            raise ValueError(f"Observation metadata mismatch in BC dataset: {dataset.path}")
        if dataset.screens.shape[1:] != screen_shape:
            raise ValueError(f"BC screen shape mismatch in dataset: {dataset.path}")
        if dataset.telemetry.shape[1] != telemetry_dim:
            raise ValueError(f"BC telemetry shape mismatch in dataset: {dataset.path}")
    if horizontal_flip_aug and telemetry_dim != SINGLE_STEP_FEATURE_DIM:
        raise ValueError(f"Horizontal flip requires {SINGLE_STEP_FEATURE_DIM} telemetry features")
    if policy_config is not None:
        expected_shape = (
            policy_config.frame_stack * policy_config.channels_per_frame,
            policy_config.image_height,
            policy_config.image_width,
        )
        if tuple(screen_shape) != expected_shape or telemetry_dim != policy_config.telemetry_dim:
            raise ValueError("BC dataset shapes do not match policy_config")

    groups: list[dict[str, Any]] = []
    seen_episodes: set[str] = set()
    for dataset_index, dataset in enumerate(datasets):
        row_start = 0
        for episode_index, (steps, original_episode) in enumerate(zip(dataset.episode_steps, dataset.episode_ids)):
            row_stop = row_start + steps
            # The same clip can appear in another archive with corrected labels.
            pixels = np.ascontiguousarray(dataset.screens[row_start:row_stop])
            episode_hash = hashlib.sha256(memoryview(pixels).cast("B")).hexdigest()
            if episode_hash in seen_episodes:
                raise ValueError(f"Duplicate BC episode content: {dataset.path} episode {original_episode}")
            seen_episodes.add(episode_hash)
            groups.append({
                "id": episode_hash,
                "dataset": str(dataset.path),
                "dataset_index": dataset_index,
                "episode_index": episode_index,
                "episode": original_episode,
                "steps": steps,
                "row_start": row_start,
                "row_stop": row_stop,
            })
            row_start = row_stop
    if len(groups) < 2:
        raise ValueError("BC needs at least two episode groups for independent validation")

    group_order = rng.permutation(len(groups))
    validation_group_count = min(len(groups) - 1, max(1, int(round(0.15 * len(groups)))))
    validation_group_indices = set(int(index) for index in group_order[:validation_group_count])
    train_episodes = [group for index, group in enumerate(groups) if index not in validation_group_indices]
    validation_episodes = [group for index, group in enumerate(groups) if index in validation_group_indices]

    def selected_rows(entries: list[dict[str, Any]], key: str) -> np.ndarray:
        return np.concatenate([
            getattr(datasets[entry["dataset_index"]], key)[entry["row_start"]:entry["row_stop"]]
            for entry in entries
        ])

    scr_train_raw = selected_rows(train_episodes, "screens")
    tel_train_raw = selected_rows(train_episodes, "telemetry")
    act_train_raw = selected_rows(train_episodes, "actions")
    scr_val = selected_rows(validation_episodes, "screens")
    tel_val = selected_rows(validation_episodes, "telemetry")
    act_val = selected_rows(validation_episodes, "actions")
    act_raw = np.concatenate([act_train_raw, act_val])
    # Release the source recordings before allocating any mirrored pixels.
    del dataset, datasets, pixels
    num_raw = int(len(act_raw))
    num_train_raw = int(len(act_train_raw))
    num_validation_raw = int(len(act_val))
    class_counts = {ACTION_NAMES[a]: int((act_raw == a).sum()) for a in range(5)}
    train_class_counts = {ACTION_NAMES[a]: int((act_train_raw == a).sum()) for a in range(5)}
    validation_class_counts = {ACTION_NAMES[a]: int((act_val == a).sum()) for a in range(5)}

    if horizontal_flip_aug:
        scr_all = np.concatenate([scr_train_raw, scr_train_raw[:, :, :, ::-1]], axis=0)
        tel_all = np.concatenate([tel_train_raw, flip_telemetry_horizontal(tel_train_raw)], axis=0)
        act_all = np.concatenate([act_train_raw, _HFLIP_ACT[act_train_raw]], axis=0)
    else:
        scr_all, tel_all, act_all = scr_train_raw, tel_train_raw, act_train_raw
    del scr_train_raw
    num_aug = int(len(act_all))

    counts_vec = np.bincount(act_all, minlength=5).astype(np.float32)
    # Mild inverse-sqrt weighting capped at 4.0x so rare actions (e.g. ROLL/JUMP) get signal
    # without overpowering NOOP and causing spastic over-firing on live gameplay.
    raw_w = np.where(counts_vec > 0, 1.0 / np.sqrt(np.maximum(counts_vec, 1.0)), 0.0)
    min_pos = float(raw_w[raw_w > 0].min()) if np.any(raw_w > 0) else 1.0
    # Unseen classes can still occur in a held-out episode. Zero weight would hide their errors.
    weights = np.where(counts_vec > 0, np.minimum(raw_w, 4.0 * min_pos), 4.0 * min_pos)
    if weights.sum() > 0:
        weights = weights * (5.0 / weights.sum())
    dev = torch.device(device)
    class_weights_t = torch.tensor(weights, dtype=torch.float32, device=dev)

    cfg = policy_config or SubwayPolicyConfig(
        frame_stack=int(screen_shape[0] // 3),
        image_height=int(screen_shape[1]),
        image_width=int(screen_shape[2]),
        telemetry_dim=int(telemetry_dim),
    )
    model = SubwayImpalaActorCritic(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)

    y_val_t = torch.as_tensor(act_val, dtype=torch.long, device=dev)
    non_noop_mask = act_val != 0

    best_val_loss = float("inf")
    best_state: dict[str, Tensor] | None = None
    best_epoch = 0
    best_metrics: tuple[float, float, float | None] = (0.0, 0.0, None)
    train_loss = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        ep_perm = rng.permutation(num_aug)
        losses: list[float] = []
        for s in range(0, len(ep_perm), batch_size):
            idx = ep_perm[s : s + batch_size]
            x_scr = torch.as_tensor(scr_all[idx], dtype=torch.uint8, device=dev)
            x_tel = torch.as_tensor(tel_all[idx], dtype=torch.float32, device=dev)
            y = torch.as_tensor(act_all[idx], dtype=torch.long, device=dev)
            logits, _ = model(x_scr, x_tel)
            loss = F.cross_entropy(logits, y, weight=class_weights_t)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        train_loss = float(np.mean(losses)) if losses else 0.0

        model.eval()
        with torch.no_grad():
            chunks = []
            for start in range(0, num_validation_raw, batch_size):
                rows = slice(start, start + batch_size)
                logits, _ = model(torch.as_tensor(scr_val[rows], device=dev), torch.as_tensor(tel_val[rows], device=dev))
                chunks.append(logits)
            val_logits = torch.cat(chunks)
            v_loss = float(F.cross_entropy(val_logits, y_val_t, weight=class_weights_t).item())
            preds = val_logits.argmax(dim=-1).cpu().numpy()
            v_acc = float((preds == act_val).mean())
            v_nn_acc = float((preds[non_noop_mask] == act_val[non_noop_mask]).mean()) if non_noop_mask.any() else None
        if progress_path is not None:
            with Path(progress_path).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "epoch": ep,
                    "epochs": epochs,
                    "train_loss": round(train_loss, 5),
                    "val_loss": round(v_loss, 5),
                    "val_accuracy": round(v_acc, 4),
                    "val_non_noop_accuracy": round(v_nn_acc, 4) if v_nn_acc is not None else None,
                    "wall_seconds": round(time.perf_counter() - t0, 1),
                }) + "\n")
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_epoch = ep
            best_metrics = (v_loss, v_acc, v_nn_acc)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("BC training did not produce a finite validation loss")
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    val_loss, val_acc, val_non_noop_acc = best_metrics

    split_metadata = {
        "method": "whole_episode",
        "seed": int(seed),
        "validation_fraction": 0.15,
        "train_episodes": train_episodes,
        "validation_episodes": validation_episodes,
        "train_raw_samples": num_train_raw,
        "validation_raw_samples": num_validation_raw,
    }
    checkpoint_metadata = {
        "source": "dawn_bc",
        "datasets": [str(path) for path in dataset_paths],
        "num_samples": num_raw,
        "num_train_samples": num_train_raw,
        "num_validation_samples": num_validation_raw,
        "num_augmented_samples": num_aug,
        "split": split_metadata,
        "val_accuracy": val_acc,
        "val_non_noop_accuracy": val_non_noop_acc,
    }
    if observation_metadata is not None:
        checkpoint_metadata["observation"] = observation_metadata
    saved = save_subway_checkpoint(
        output_checkpoint,
        model=model,
        optimizer=opt,
        counters={"policy_version": 1, "optimizer_steps": epochs * ((num_aug + batch_size - 1) // batch_size), "transitions_processed": num_aug},
        metadata=checkpoint_metadata,
    )
    return {
        "saved_checkpoint": str(saved),
        "num_samples": num_raw,
        "num_train_samples": num_train_raw,
        "num_validation_samples": num_validation_raw,
        "num_train_episodes": len(train_episodes),
        "num_validation_episodes": len(validation_episodes),
        "num_augmented_samples": num_aug,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "train_loss": round(train_loss, 4),
        "val_loss": round(val_loss, 4),
        "val_accuracy": round(val_acc, 4),
        "val_non_noop_accuracy": round(val_non_noop_acc, 4) if val_non_noop_acc is not None else None,
        "class_counts": class_counts,
        "train_class_counts": train_class_counts,
        "validation_class_counts": validation_class_counts,
        "split": split_metadata,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
