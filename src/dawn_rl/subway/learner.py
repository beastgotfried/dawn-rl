"""Pure PyTorch Behavior Cloning and Exact-KL PPO learner for the Dawn-RL Subway engine."""
from __future__ import annotations

from dataclasses import asdict, dataclass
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
    learning_rate: float = 1.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    entropy_coef: float = 0.008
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
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate, eps=1e-5)
        self.counters: dict[str, int] = dict(
            counters or {"policy_version": 0, "optimizer_steps": 0, "transitions_processed": 0}
        )

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        config: SubwayPPOConfig | None = None,
        *,
        device: str | torch.device = "cpu",
        load_optimizer: bool = True,
    ) -> SubwayPPOLearner:
        model, raw = load_subway_checkpoint(path, device=device)
        learner = cls(model, config=config, device=device, counters=raw.get("counters"))
        if load_optimizer and "optimizer_state" in raw:
            learner.optimizer.load_state_dict(raw["optimizer_state"])
            # Apply requested learning rate on resume
            for pg in learner.optimizer.param_groups:
                pg["lr"] = learner.config.learning_rate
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

    def update(self, batch: SubwayRolloutBatch, *, seed: int = 0) -> dict[str, Any]:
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
        last_pg_loss = 0.0
        last_v_loss = 0.0
        last_ent = 0.0
        last_clip = 0.0

        for ep in range(cfg.epochs):
            perm = torch.randperm(n, generator=gen)
            for s in range(0, n, cfg.minibatch_size):
                idx = perm[s : s + cfg.minibatch_size]
                scr = batch.screens[idx].to(self.device)
                tel = batch.telemetry[idx].to(self.device)
                act = batch.actions[idx].to(self.device)
                old_lp = batch.old_log_probs[idx].to(self.device)
                mb_adv = advantages[idx].to(self.device)
                mb_ret = returns[idx].to(self.device)
                mb_mask = batch.action_masks[idx].to(self.device) if batch.action_masks is not None else None

                _, new_lp, entropy, new_val = self.model.get_action_and_value(
                    scr, tel, action=act, action_mask=mb_mask
                )
                log_ratio = new_lp - old_lp
                ratio = log_ratio.exp()

                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()
                ent_mean = entropy.mean()
                loss = pg_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent_mean

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                self.counters["optimizer_steps"] += 1

                last_pg_loss = float(pg_loss.item())
                last_v_loss = float(v_loss.item())
                last_ent = float(ent_mean.item())
                last_clip = float(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())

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
            if cfg.target_kl is not None and exact_kl > cfg.target_kl:
                early_stop_epoch = ep + 1
                break

        self.model.eval()
        self.counters["policy_version"] += 1
        self.counters["transitions_processed"] += n
        return {
            "policy_version": self.counters["policy_version"],
            "optimizer_steps": self.counters["optimizer_steps"],
            "transitions_processed": self.counters["transitions_processed"],
            "batch_size": n,
            "epochs_completed": len(epoch_kls),
            "epoch_exact_kls": epoch_kls,
            "early_stop_epoch": early_stop_epoch,
            "explained_variance_before": round(ev_before, 4),
            "policy_loss": round(last_pg_loss, 5),
            "value_loss": round(last_v_loss, 5),
            "entropy": round(last_ent, 4),
            "clip_fraction": round(last_clip, 4),
        }

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> Path:
        return save_subway_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            counters=self.counters,
            metadata={"ppo_config": self.config.to_dict(), **(metadata or {})},
        )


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
) -> dict[str, Any]:
    """Supervised Behavior Cloning directly into native Dawn-RL SubwayImpalaActorCritic."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    screens_parts: list[np.ndarray] = []
    tel_parts: list[np.ndarray] = []
    act_parts: list[np.ndarray] = []
    for p in dataset_paths:
        data = np.load(p, allow_pickle=False)
        scr = data["screens"] if "screens" in data else data["obs"]
        screens_parts.append(scr.astype(np.uint8, copy=False))
        if "telemetry" in data:
            tel_parts.append(data["telemetry"].astype(np.float32, copy=False))
        else:
            tel_parts.append(np.zeros((len(scr), SINGLE_STEP_FEATURE_DIM), dtype=np.float32))
        act_parts.append(data["actions"].astype(np.int64, copy=False))

    scr_raw = np.concatenate(screens_parts, axis=0)
    tel_raw = np.concatenate(tel_parts, axis=0)
    act_raw = np.concatenate(act_parts, axis=0)
    num_raw = int(len(act_raw))
    class_counts = {ACTION_NAMES[a]: int((act_raw == a).sum()) for a in range(5)}

    if horizontal_flip_aug and scr_raw.ndim == 4:
        scr_all = np.concatenate([scr_raw, np.ascontiguousarray(scr_raw[:, :, :, ::-1])], axis=0)
        tel_all = np.concatenate([tel_raw, flip_telemetry_horizontal(tel_raw)], axis=0)
        act_all = np.concatenate([act_raw, _HFLIP_ACT[act_raw]], axis=0)
    else:
        scr_all, tel_all, act_all = scr_raw, tel_raw, act_raw
    num_aug = int(len(act_all))

    perm = rng.permutation(num_aug)
    val_n = max(1, int(round(0.15 * num_aug))) if num_aug >= 10 else 0
    val_idx = perm[:val_n]
    tr_idx = perm[val_n:] if val_n > 0 else perm

    counts_vec = np.bincount(act_all[tr_idx], minlength=5).astype(np.float32)
    # Mild inverse-sqrt weighting capped at 4.0x so rare actions (e.g. ROLL/JUMP) get signal
    # without overpowering NOOP and causing spastic over-firing on live gameplay.
    raw_w = np.where(counts_vec > 0, 1.0 / np.sqrt(np.maximum(counts_vec, 1.0)), 0.0)
    min_pos = float(raw_w[raw_w > 0].min()) if np.any(raw_w > 0) else 1.0
    weights = np.minimum(raw_w, 4.0 * min_pos)
    if weights.sum() > 0:
        weights = weights * (5.0 / weights.sum())
    dev = torch.device(device)
    class_weights_t = torch.tensor(weights, dtype=torch.float32, device=dev)

    cfg = policy_config or SubwayPolicyConfig(
        frame_stack=int(scr_raw.shape[1] // 3),
        image_height=int(scr_raw.shape[2]),
        image_width=int(scr_raw.shape[3]),
        telemetry_dim=int(tel_raw.shape[1]),
    )
    model = SubwayImpalaActorCritic(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)

    eval_idx = val_idx if len(val_idx) > 0 else tr_idx
    x_val_scr = torch.as_tensor(scr_all[eval_idx], dtype=torch.uint8, device=dev)
    x_val_tel = torch.as_tensor(tel_all[eval_idx], dtype=torch.float32, device=dev)
    y_val_t = torch.as_tensor(act_all[eval_idx], dtype=torch.long, device=dev)
    y_val_np = act_all[eval_idx]
    non_noop_mask = y_val_np != 0

    best_val_loss = float("inf")
    best_state: dict[str, Tensor] | None = None
    best_epoch = 0
    best_metrics: tuple[float, float, float] = (0.0, 0.0, 0.0)
    train_loss = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        ep_perm = rng.permutation(tr_idx)
        losses: list[float] = []
        for s in range(0, len(ep_perm), batch_size):
            idx = ep_perm[s : s + batch_size]
            x_scr = torch.as_tensor(scr_all[idx], dtype=torch.uint8, device=dev)
            x_tel = torch.as_tensor(tel_all[idx], dtype=torch.float32, device=dev)
            y = torch.as_tensor(act_all[idx], dtype=torch.long, device=dev)
            logits, _ = model(x_scr, x_tel)
            loss = F.cross_entropy(logits, y, weight=class_weights_t, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        train_loss = float(np.mean(losses)) if losses else 0.0

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(x_val_scr, x_val_tel)
            v_loss = float(F.cross_entropy(val_logits, y_val_t, weight=class_weights_t, label_smoothing=0.05).item())
            preds = val_logits.argmax(dim=-1).cpu().numpy()
            v_acc = float((preds == y_val_np).mean())
            v_nn_acc = float((preds[non_noop_mask] == y_val_np[non_noop_mask]).mean()) if non_noop_mask.any() else v_acc
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_epoch = ep
            best_metrics = (v_loss, v_acc, v_nn_acc)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    val_loss, val_acc, val_non_noop_acc = best_metrics

    saved = save_subway_checkpoint(
        output_checkpoint,
        model=model,
        optimizer=opt,
        counters={"policy_version": 1, "optimizer_steps": epochs * max(1, len(tr_idx) // max(1, batch_size)), "transitions_processed": num_aug},
        metadata={
            "source": "dawn_bc",
            "datasets": [str(p) for p in dataset_paths],
            "val_accuracy": val_acc,
            "val_non_noop_accuracy": val_non_noop_acc,
        },
    )
    return {
        "saved_checkpoint": str(saved),
        "num_samples": num_raw,
        "num_augmented_samples": num_aug,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "train_loss": round(train_loss, 4),
        "val_loss": round(val_loss, 4),
        "val_accuracy": round(val_acc, 4),
        "val_non_noop_accuracy": round(val_non_noop_acc, 4),
        "class_counts": class_counts,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
