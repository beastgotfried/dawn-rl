"""PPO learner for the HUD-aware policy, independent of live device access.

Rollouts must be chronological transitions from ONE frozen policy version.
For a time-limit truncation, ``next_values`` must describe the final observation
before reset, never the first observation of the next episode. This module has
no capture, controls, reward estimator, reset logic, or LLM calls.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
import time
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor

from .hud_policy import HUD_MODEL_TYPE, HudImpalaActorCritic, HudPolicyConfig
from .policy import ACTION_NAMES
from .hill_memory import CourseMemory


def _integer(value: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _real(value: object, name: str, *, minimum: float, maximum: float | None = None,
          inclusive_minimum: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    parsed = float(value)
    if parsed < minimum or (parsed == minimum and not inclusive_minimum) or (maximum is not None and parsed > maximum):
        raise ValueError(f"{name} is outside its supported range")
    return parsed


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatch_size: int = 32
    normalize_advantages: bool = True
    target_kl: float | None = 0.03
    kl_stop_mode: str = "minibatch"

    def __post_init__(self) -> None:
        for name in ("learning_rate", "max_grad_norm"):
            object.__setattr__(self, name, _real(getattr(self, name), name, minimum=0))
        for name in ("gamma", "gae_lambda"):
            object.__setattr__(self, name, _real(getattr(self, name), name, minimum=0, maximum=1, inclusive_minimum=True))
        object.__setattr__(self, "clip_coef", _real(self.clip_coef, "clip_coef", minimum=0, maximum=1))
        for name in ("entropy_coef", "value_coef"):
            object.__setattr__(self, name, _real(getattr(self, name), name, minimum=0, inclusive_minimum=True))
        for name in ("epochs", "minibatch_size"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        if not isinstance(self.normalize_advantages, bool):
            raise ValueError("normalize_advantages must be boolean")
        if self.target_kl is not None:
            object.__setattr__(self, "target_kl", _real(self.target_kl, "target_kl", minimum=0))
        if self.kl_stop_mode not in ("minibatch", "epoch_exact"):
            raise ValueError("kl_stop_mode must be minibatch or epoch_exact")

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        if values.get("kl_stop_mode") == "minibatch":
            values.pop("kl_stop_mode", None)
        return values


def _cpu_tensor(value: object, name: str) -> Tensor:
    if not isinstance(value, Tensor) or value.device.type != "cpu":
        raise TypeError(f"{name} must be a CPU tensor")
    return value.detach().clone().contiguous()


@dataclass(frozen=True)
class RolloutBatch:
    """Owned detached CPU tensors, one transition per row.

    ``policy_version`` is a single nonnegative integer, not per-row versions.
    A rollout can contain several episodes, identified by terminal/truncation
    flags; rows must not interleave multiple environments. No training-time
    image normalization occurs in storage: pixels remain uint8.
    Telemetry is float32 [T,D] or independent full windows [T,W,D]; minibatch
    indexing shuffles rows, preserving each window intact.
    """

    observations: dict[str, Tensor]
    actions: Tensor
    rewards: Tensor
    values: Tensor
    old_log_probs: Tensor
    next_values: Tensor
    terminated: Tensor
    truncated: Tensor
    policy_version: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy_version", _integer(self.policy_version, "policy_version", minimum=0))
        if not isinstance(self.observations, dict) or set(self.observations) not in (
                {"screen", "fuel", "rpm"}, {"screen", "fuel", "rpm", "telemetry"}):
            raise ValueError("observations must contain exactly screen, fuel, rpm (and optional telemetry)")
        owned = {}
        size = None
        for name, raw in self.observations.items():
            tensor = _cpu_tensor(raw, name)
            if name == "telemetry":
                if (tensor.dtype != torch.float32 or tensor.ndim not in (2, 3)
                        or any(dimension <= 0 for dimension in tensor.shape)
                        or (tensor.ndim == 3 and not 2 <= tensor.shape[1] <= 64)):
                    raise ValueError("telemetry must be nonempty float32 [T,D] or [T,W,D] with W in [2,64]")
                if not bool(torch.isfinite(tensor).all()):
                    raise ValueError("telemetry must contain finite float32 values")
            else:
                if tensor.dtype != torch.uint8 or tensor.ndim != 4 or any(dimension <= 0 for dimension in tensor.shape):
                    raise ValueError(f"{name} must be nonempty uint8 [T,C,H,W]")
            if size is not None and tensor.shape[0] != size:
                raise ValueError("observation lengths must match")
            size = tensor.shape[0]
            owned[name] = tensor
        object.__setattr__(self, "observations", owned)
        for name in ("actions", "rewards", "values", "old_log_probs", "next_values", "terminated", "truncated"):
            tensor = _cpu_tensor(getattr(self, name), name)
            if tensor.shape != (size,):
                raise ValueError(f"{name} must have shape [T]")
            if name == "actions":
                if tensor.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                    raise TypeError("actions must be an integer tensor")
                if bool(((tensor < 0) | (tensor >= len(ACTION_NAMES))).any()):
                    raise ValueError("actions are outside the HCR action space")
                tensor = tensor.long()
            elif name in ("terminated", "truncated"):
                if tensor.dtype != torch.bool:
                    raise TypeError(f"{name} must be a boolean tensor")
            else:
                if not tensor.is_floating_point():
                    raise TypeError(f"{name} must be floating point")
                tensor = tensor.float()
                if not bool(torch.isfinite(tensor).all()):
                    raise ValueError(f"{name} must contain finite float32 values")
                if name == "old_log_probs" and bool((tensor > 1e-6).any()):
                    raise ValueError("old_log_probs cannot be positive")
            object.__setattr__(self, name, tensor)

    @property
    def size(self) -> int:
        return self.actions.numel()


def compute_gae(batch: RolloutBatch, config: PPOConfig | None = None) -> tuple[Tensor, Tensor]:
    """Return unnormalized advantages and lambda-return value targets on CPU.

    A true terminal suppresses bootstrap. A truncation keeps bootstrap but
    suppresses recursion across the episode boundary. The rollout's last row
    always bootstraps from its own next_values when it is not truly terminal.
    """
    cfg = config if config is not None else PPOConfig()
    advantages = torch.empty_like(batch.rewards)
    next_advantage = torch.zeros((), dtype=torch.float32)
    with torch.no_grad():
        for index in reversed(range(batch.size)):
            bootstrap = 0.0 if batch.terminated[index].item() else 1.0
            continuation = 0.0 if (batch.terminated[index] | batch.truncated[index]).item() else 1.0
            delta = batch.rewards[index] + cfg.gamma * batch.next_values[index] * bootstrap - batch.values[index]
            next_advantage = delta + cfg.gamma * cfg.gae_lambda * continuation * next_advantage
            advantages[index] = next_advantage
        returns = advantages + batch.values
    if not bool(torch.isfinite(advantages).all() and torch.isfinite(returns).all()):
        raise ValueError("GAE overflowed; inspect rewards, values, and rollout length")
    return advantages, returns


def _tree_to_cpu(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _tree_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_tree_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_tree_to_cpu(item) for item in value)
    return value


def _validate_finite_tree(value: Any) -> None:
    if isinstance(value, Tensor) and (value.is_floating_point() or value.is_complex()):
        if not bool(torch.isfinite(value).all()):
            raise ValueError("checkpoint contains nonfinite tensors")
    elif isinstance(value, dict):
        for child in value.values():
            _validate_finite_tree(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _validate_finite_tree(child)
    elif isinstance(value, Real) and not math.isfinite(value):
        raise ValueError("checkpoint contains nonfinite numbers")


def _validate_adam_state(state: dict, model: HudImpalaActorCritic, config: PPOConfig) -> None:
    groups = state.get("param_groups")
    states = state.get("state")
    if not isinstance(groups, list) or len(groups) != 1 or not isinstance(states, dict):
        raise ValueError("checkpoint must contain one Adam parameter group")
    group = groups[0]
    parameters = list(model.parameters())
    if not isinstance(group, dict) or not isinstance(group.get("params"), list) or len(group["params"]) != len(parameters):
        raise ValueError("checkpoint optimizer parameter group differs from model")
    if len(set(group["params"])) != len(parameters):
        raise ValueError("checkpoint optimizer parameter IDs are duplicated")
    expected = {"lr": config.learning_rate, "eps": 1e-5, "betas": (0.9, 0.999),
                "weight_decay": 0, "amsgrad": False, "maximize": False}
    if any(group.get(key) != value for key, value in expected.items()):
        raise ValueError("checkpoint Adam hyperparameters disagree with learner configuration")
    if states and set(states) != set(group["params"]):
        raise ValueError("checkpoint Adam state must cover every parameter")
    for parameter_id, parameter in zip(group["params"], parameters):
        if parameter_id not in states:
            continue  # Adam state is empty before the first optimizer step.
        values = states[parameter_id]
        if not isinstance(values, dict) or set(values) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("checkpoint Adam state has invalid fields")
        step = values["step"]
        if not isinstance(step, Tensor) or step.numel() != 1 or step.item() < 0 or step.item() != int(step.item()):
            raise ValueError("checkpoint Adam step is invalid")
        for key in ("exp_avg", "exp_avg_sq"):
            tensor = values[key]
            if not isinstance(tensor, Tensor) or tensor.shape != parameter.shape or tensor.dtype != parameter.dtype:
                raise ValueError("checkpoint Adam moment shape or dtype differs from parameter")
            if key == "exp_avg_sq" and bool((tensor < 0).any()):
                raise ValueError("checkpoint Adam second moments must be nonnegative")


def _initialize_windowed_adam_state(optimizer: torch.optim.Adam, model: HudImpalaActorCritic) -> None:
    """Keep full Adam coverage when a windowed learner freezes visual weights."""
    if model.config.telemetry_window > 1 and not optimizer.state:
        for parameter in model.parameters():
            optimizer.state[parameter] = {
                "step": torch.zeros((), dtype=torch.float32),
                "exp_avg": torch.zeros_like(parameter),
                "exp_avg_sq": torch.zeros_like(parameter),
            }


class PPOTrainer:
    """Synchronous on-policy learner; collection must stop during update().

    Only CPU and MPS are supported. ``update`` is transactional on exceptions:
    model, optimizer, shuffle state, and counters are restored. Caller-owned
    rollouts are not mutated. Keep a separate environment checkpoint/manifest
    for game state: learner checkpoints do not restore the Android emulator.
    """

    def __init__(self, model: HudImpalaActorCritic, config: PPOConfig | None = None,
                 *, device: str = "cpu", seed: int = 7,
                 observer: Callable[[PPOTrainer, RolloutBatch, dict[str, Any]], None] | None = None):
        if not isinstance(model, HudImpalaActorCritic):
            raise TypeError("model must be HudImpalaActorCritic")
        if config is not None and not isinstance(config, PPOConfig):
            raise TypeError("config must be PPOConfig")
        if device not in {"cpu", "mps"}:
            raise ValueError("device must be cpu or mps")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable")
        if observer is not None and not callable(observer):
            raise TypeError("observer must be callable or None")
        # Optional diagnostics run only at a committed optimizer boundary.
        # A callback is a runtime attachment, never serialized in checkpoints.
        self.observer = observer
        self.config = config if config is not None else PPOConfig()
        self.device = device
        self.model = model.to(device).eval()
        self.course_memory = CourseMemory() if model.config.course_memory is not None else None
        if model.config.telemetry_window > 1:
            self.model.set_visual_backbone_frozen(freeze_policy_head=True)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate, eps=1e-5)
        # Adam's lazy initialization otherwise leaves frozen parameters absent
        # from checkpoints, which the strict full-coverage validator rejects.
        _initialize_windowed_adam_state(self.optimizer, self.model)
        self.shuffle_generator = torch.Generator(device="cpu")
        self.shuffle_generator.manual_seed(_integer(seed, "seed", minimum=0))
        self.policy_version = 0
        self.optimizer_steps = 0
        self.rollouts_processed = 0
        self.transitions_processed = 0

    def update(self, batch: RolloutBatch) -> dict[str, Any]:
        if not isinstance(batch, RolloutBatch):
            raise TypeError("batch must be RolloutBatch")
        # Revalidate and clone: frozen dataclasses do not make tensor storage
        # immutable if a caller manually edits a public tensor after creation.
        owned = RolloutBatch(**{field: getattr(batch, field) for field in batch.__dataclass_fields__})
        if owned.policy_version != self.policy_version:
            raise ValueError("rollout policy_version does not match the current frozen policy")
        for name, shape in self.model.config.observation_shapes.items():
            if name not in owned.observations or tuple(owned.observations[name].shape[1:]) != shape:
                raise ValueError(f"rollout {name} shape differs from the model")
        if set(owned.observations) != set(self.model.config.observation_shapes):
            raise ValueError("rollout observation keys differ from the model")
        advantages, returns = compute_gae(owned, self.config)
        raw_advantages = advantages.clone()
        if self.config.normalize_advantages and owned.size > 1:
            advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
        initial_model = copy.deepcopy(self.model.state_dict())
        initial_optimizer = copy.deepcopy(self.optimizer.state_dict())
        initial_shuffle = self.shuffle_generator.get_state()
        self.model.train()
        metrics = []
        early_stop_kl = None
        epochs_started = 0
        epochs_completed = 0
        row_exposures = torch.zeros(owned.size, dtype=torch.int32)
        early_stop_minibatch = None
        epoch_exact_kls: list[float] = []
        try:
            # Pre-stage rollout tensors onto self.device once when bounded by
            # 512 MiB so multi-epoch minibatches and KL diagnostics avoid
            # repeating 10+ full CPU->MPS copies per update.
            obs_bytes = sum(t.element_size() * t.nelement() for t in owned.observations.values())
            prestage_obs = self.device != "cpu" and obs_bytes <= 512 * 1024 * 1024
            dev_observations = (
                {name: tensor.to(self.device) for name, tensor in owned.observations.items()}
                if prestage_obs else owned.observations
            )
            dev_actions = owned.actions.to(self.device)
            dev_old_log_probs = owned.old_log_probs.to(self.device)
            dev_returns = returns.to(self.device)
            dev_advantages = advantages.to(self.device)
            params = tuple(self.model.parameters())

            def _slice_obs(idx):
                if prestage_obs:
                    return {name: tensor[idx] for name, tensor in dev_observations.items()}
                return {name: tensor[idx].to(self.device) for name, tensor in dev_observations.items()}

            # Retain only the three-action distributions, not another model or
            # image batch. This reference is the frozen pre-update policy;
            # sampled-action KL remains the historical stopping safeguard.
            initial_log_distributions = []
            initial_sample_log_mismatch = 0.0
            self.model.eval()
            with torch.inference_mode():
                for start in range(0, owned.size, self.config.minibatch_size):
                    end = min(start + self.config.minibatch_size, owned.size)
                    images = _slice_obs(slice(start, end))
                    logits, _ = self.model(images)
                    logs = torch.log_softmax(logits, dim=-1)
                    if not bool(torch.isfinite(logs).all()):
                        raise FloatingPointError("nonfinite pre-update categorical distribution")
                    selected_logs = logs.gather(1, dev_actions[start:end].unsqueeze(1)).squeeze(1)
                    initial_sample_log_mismatch = max(
                        initial_sample_log_mismatch,
                        float((selected_logs - dev_old_log_probs[start:end]).abs().max().item()))
                    initial_log_distributions.append(logs.detach().clone())
            initial_log_distributions = torch.cat(initial_log_distributions)
            initial_probs = initial_log_distributions.exp()
            self.model.train()
            for epoch in range(self.config.epochs):
                epochs_started += 1
                order = torch.randperm(owned.size, generator=self.shuffle_generator)
                order_dev = order.to(self.device) if self.device != "cpu" else order
                for start in range(0, owned.size, self.config.minibatch_size):
                    indices = order[start:start + self.config.minibatch_size]
                    dev_idx = order_dev[start:start + self.config.minibatch_size]
                    images = _slice_obs(dev_idx if prestage_obs else indices)
                    actions = dev_actions[dev_idx]
                    old_log_probs = dev_old_log_probs[dev_idx]
                    targets = dev_returns[dev_idx]
                    minibatch_advantages = dev_advantages[dev_idx]
                    logits, values = self.model(images)
                    _, log_probs, entropy, values = self.model.get_action_and_value_from_output(
                        logits, values, action=actions)
                    log_ratio = log_probs - old_log_probs
                    ratio = log_ratio.exp()
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    if not bool((torch.isfinite(ratio).all() & torch.isfinite(approx_kl)).item()):
                        raise FloatingPointError("nonfinite PPO importance ratio or KL")
                    if self.config.target_kl is not None:
                        if self.config.kl_stop_mode == "minibatch":
                            approx_kl_val = float(approx_kl.detach().item())
                            if approx_kl_val > self.config.target_kl:
                                early_stop_kl = approx_kl_val
                                early_stop_minibatch = {
                                    "epoch": epoch, "minibatch": start // self.config.minibatch_size,
                                    "row_indices": indices.tolist(), "samples": len(indices),
                                    "approx_kl": early_stop_kl,
                                }
                                break  # Do not apply the offending minibatch's update.
                        else:
                            # Emergency brake only if exact categorical KL on this
                            # minibatch exceeds 3x target_kl; normal stopping runs
                            # on full-batch exact KL at epoch boundaries so every
                            # row receives full-epoch coverage.
                            current_logs = torch.log_softmax(logits.detach(), dim=-1)
                            ref_logs = initial_log_distributions[dev_idx]
                            ref_p = initial_probs[dev_idx]
                            mb_exact_kl = float((ref_p * (ref_logs - current_logs)).sum(dim=-1).clamp_min(0).mean().item())
                            if not math.isfinite(mb_exact_kl):
                                raise FloatingPointError("nonfinite minibatch exact categorical KL")
                            if mb_exact_kl > 3.0 * self.config.target_kl:
                                early_stop_kl = mb_exact_kl
                                early_stop_minibatch = {
                                    "epoch": epoch, "minibatch": start // self.config.minibatch_size,
                                    "row_indices": indices.tolist(), "samples": len(indices),
                                    "exact_categorical_kl": early_stop_kl,
                                    "trigger": "emergency_3x_exact_kl",
                                }
                                break
                    unclipped = -minibatch_advantages * ratio
                    clipped = -minibatch_advantages * ratio.clamp(1 - self.config.clip_coef, 1 + self.config.clip_coef)
                    policy_loss = torch.maximum(unclipped, clipped).mean()
                    value_loss = 0.5 * (values - targets).square().mean()
                    entropy_mean = entropy.mean()
                    loss = policy_loss + self.config.value_coef * value_loss - self.config.entropy_coef * entropy_mean
                    if not bool(torch.isfinite(loss).item()):
                        raise FloatingPointError("nonfinite PPO loss")
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        params, self.config.max_grad_norm, error_if_nonfinite=True,
                    )
                    self.optimizer.step()
                    # Single fused parameter finiteness check replaces 54
                    # separate MPS->CPU pipeline flushes per minibatch.
                    with torch.no_grad():
                        if not bool(torch.stack([parameter.isfinite().all() for parameter in params]).all().item()):
                            raise FloatingPointError("optimizer produced nonfinite policy weights")
                        clip_frac = ((ratio - 1).abs() > self.config.clip_coef).float().mean()
                        scalars = torch.stack((
                            loss.detach(), policy_loss.detach(), value_loss.detach(),
                            entropy_mean.detach(), approx_kl.detach(), clip_frac.detach(),
                            grad_norm.detach().to(dtype=loss.dtype, device=loss.device),
                        )).cpu().tolist()
                    row_exposures[indices] += 1
                    metrics.append({
                        "samples": len(indices), "loss": float(scalars[0]),
                        "policy_loss": float(scalars[1]), "value_loss": float(scalars[2]),
                        "entropy": float(scalars[3]), "approx_kl": float(scalars[4]),
                        "clip_fraction": float(scalars[5]),
                        "grad_norm_before_clip": float(scalars[6]),
                    })
                if early_stop_kl is not None:
                    break
                epochs_completed += 1
                if self.config.kl_stop_mode == "epoch_exact" and self.config.target_kl is not None:
                    self.model.eval()
                    epoch_kl_sum = 0.0
                    with torch.inference_mode():
                        for start in range(0, owned.size, self.config.minibatch_size):
                            end = min(start + self.config.minibatch_size, owned.size)
                            images = _slice_obs(slice(start, end))
                            logits, _ = self.model(images)
                            current_logs = torch.log_softmax(logits, dim=-1)
                            ref_logs = initial_log_distributions[start:end]
                            ref_p = initial_probs[start:end]
                            kl_vals = (ref_p * (ref_logs - current_logs)).sum(dim=-1).clamp_min(0)
                            if not bool(torch.isfinite(kl_vals).all().item()):
                                raise FloatingPointError("nonfinite epoch exact categorical KL")
                            epoch_kl_sum += float(kl_vals.sum().item())
                    self.model.train()
                    epoch_exact_kl = epoch_kl_sum / owned.size
                    epoch_exact_kls.append(epoch_exact_kl)
                    if epoch_exact_kl > self.config.target_kl:
                        early_stop_kl = epoch_exact_kl
                        early_stop_minibatch = {
                            "epoch": epoch, "minibatch": None,
                            "samples": owned.size,
                            "exact_categorical_kl": epoch_exact_kl,
                            "trigger": "epoch_exact_kl",
                        }
                        break
            # The accepted minibatch average mixes intermediate policies and is
            # not the final policy's KL. Measure the committed candidate against
            # every rollout action while gameplay is already stopped. Chunking
            # keeps this diagnostic's memory bound identical to a minibatch.
            self.model.eval()
            diagnostic_started = time.monotonic()
            final_kl_sum = 0.0
            final_exact_kl_sum = 0.0
            final_exact_kl_max = 0.0
            final_clipped = 0
            final_max_abs_log_ratio = 0.0
            with torch.inference_mode():
                for start in range(0, owned.size, self.config.minibatch_size):
                    end = min(start + self.config.minibatch_size, owned.size)
                    images = _slice_obs(slice(start, end))
                    logits, values = self.model(images)
                    _, log_probs, _, _ = self.model.get_action_and_value_from_output(
                        logits, values, action=dev_actions[start:end])
                    current_logs = torch.log_softmax(logits, dim=-1)
                    reference_logs = initial_log_distributions[start:end]
                    reference_p = initial_probs[start:end]
                    categorical_kl = (reference_p * (reference_logs - current_logs)).sum(dim=-1)
                    if not bool(torch.isfinite(categorical_kl).all().item()):
                        raise FloatingPointError("nonfinite final exact categorical PPO KL")
                    # Roundoff can produce tiny negative values for identical
                    # distributions. Exact mathematical KL is nonnegative.
                    categorical_kl = categorical_kl.clamp_min(0)
                    log_ratio = log_probs - dev_old_log_probs[start:end]
                    ratio = log_ratio.exp()
                    kl = (ratio - 1) - log_ratio
                    if not bool(torch.isfinite(kl).all().item()):
                        raise FloatingPointError("nonfinite final full-batch PPO KL")
                    diag_vals = torch.stack((
                        categorical_kl.sum(),
                        categorical_kl.max(),
                        kl.sum(),
                        ((ratio - 1).abs() > self.config.clip_coef).sum().to(dtype=kl.dtype),
                        log_ratio.abs().max(),
                    )).cpu().tolist()
                    final_exact_kl_sum += float(diag_vals[0])
                    final_exact_kl_max = max(final_exact_kl_max, float(diag_vals[1]))
                    final_kl_sum += float(diag_vals[2])
                    final_clipped += int(round(diag_vals[3]))
                    final_max_abs_log_ratio = max(final_max_abs_log_ratio, float(diag_vals[4]))
            diagnostic_seconds = time.monotonic() - diagnostic_started
        except BaseException:
            self.model.load_state_dict(initial_model, strict=True)
            self.optimizer.load_state_dict(initial_optimizer)
            self.shuffle_generator.set_state(initial_shuffle)
            self.optimizer.zero_grad(set_to_none=True)
            raise
        finally:
            self.model.eval()
        steps = len(metrics)
        self.optimizer_steps += steps
        self.rollouts_processed += 1
        self.transitions_processed += owned.size
        if steps:
            self.policy_version += 1
        total_samples = sum(item["samples"] for item in metrics)
        averages = {name: (sum(item[name] * item["samples"] for item in metrics) / total_samples if total_samples else None)
                    for name in ("loss", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "grad_norm_before_clip")}
        returns_variance = float(returns.var(unbiased=False).item())
        explained_variance = (1 - float((returns - owned.values).var(unbiased=False).item()) / returns_variance
                              if returns_variance > 0 else None)
        result = {
            **averages, "rollout_steps": owned.size, "optimizer_steps": steps,
            "total_optimizer_steps": self.optimizer_steps, "epochs_started": epochs_started,
            "epochs_completed": epochs_completed, "optimizer_exposures": total_samples,
            "mean_optimizer_exposures_per_row": total_samples / owned.size,
            "unique_rows_optimized": int((row_exposures > 0).sum().item()),
            "optimizer_row_exposures": row_exposures.tolist(),
            "unique_row_coverage": float((row_exposures > 0).float().mean().item()),
            "unoptimized_rows": int((row_exposures == 0).sum().item()),
            "early_stop_minibatch": early_stop_minibatch,
            "final_full_batch_approx_kl": final_kl_sum / owned.size,
            "final_full_batch_exact_categorical_kl": final_exact_kl_sum / owned.size,
            "final_full_batch_max_exact_categorical_kl": final_exact_kl_max,
            "exact_kl_reference": "frozen_pre_update_policy",
            "pre_update_max_abs_behavior_log_probability_error": initial_sample_log_mismatch,
            "final_full_batch_clip_fraction": final_clipped / owned.size,
            "final_full_batch_max_abs_log_ratio": final_max_abs_log_ratio,
            "final_full_batch_diagnostic_seconds": diagnostic_seconds,
            "early_stop_kl": early_stop_kl, "kl_stop_mode": self.config.kl_stop_mode,
            "epoch_exact_kls": epoch_exact_kls, "updated": steps > 0,
            "policy_version": self.policy_version, "advantage_mean_before_normalization": float(raw_advantages.mean().item()),
            "explained_variance_before_update": explained_variance,
        }
        if self.observer is not None:
            try:
                self.observer(self, owned, copy.deepcopy(result))
            except Exception as exc:
                # Telemetry failure must not undo a completed learning update
                # or make a caller retry the same on-policy rollout.
                result["observer_error"] = {
                    "type": type(exc).__name__,
                    "message": "Diagnostic observer failed; completed learner update retained.",
                }
        return result

    def save_checkpoint(self, path: str | Path, *, overwrite: bool = True) -> Path:
        """Save learner state, CPU RNG, MPS RNG when used, and shuffle RNG.

        The file contains tensors and primitive containers, not executable model
        instances. It is an optimizer-boundary checkpoint: no partial rollout,
        environment state, frame calibration, or external RNG state is included.
        Cross-backend loading is supported but exact replay is not promised.
        ``overwrite=False`` publishes exclusively: a pre-existing destination,
        including a symlink, is never replaced.  Both modes fsync the complete
        temporary payload before publication; directory fsync follows publication.
        """
        destination = Path(path).expanduser()
        if type(overwrite) is not bool:
            raise TypeError("overwrite must be an explicit boolean")
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1, "checkpoint_type": "hud_ppo_learner", "model_type": HUD_MODEL_TYPE,
            "model_config": self.model.config.to_dict(), "ppo_config": self.config.to_dict(),
            "action_names": list(ACTION_NAMES), "source_device": self.device,
            "model_state": _tree_to_cpu(self.model.state_dict()),
            "optimizer_state": _tree_to_cpu(self.optimizer.state_dict()),
            "policy_version": self.policy_version, "optimizer_steps": self.optimizer_steps,
            "rollouts_processed": self.rollouts_processed, "transitions_processed": self.transitions_processed,
            "shuffle_rng_state": self.shuffle_generator.get_state(),
            "torch_cpu_rng_state": torch.get_rng_state(),
            "torch_mps_rng_state": torch.mps.get_rng_state().cpu() if self.device == "mps" else None,
        }
        if self.course_memory is not None:
            payload['course_memory'] = self.course_memory.export()
        _validate_finite_tree(payload)
        # A failed write must not destroy the previous complete checkpoint.
        import os
        import tempfile
        descriptor, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
        os.close(descriptor)
        try:
            torch.save(payload, temporary)
            with open(temporary, "rb") as stream:
                os.fsync(stream.fileno())
            if overwrite:
                os.replace(temporary, destination)
            else:
                os.link(temporary, destination)
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return destination

    @classmethod
    def load_checkpoint(cls, path: str | Path, *, device: str = "cpu", restore_rng: bool = True) -> PPOTrainer:
        payload = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("format_version") != 1 or payload.get("checkpoint_type") != "hud_ppo_learner" or payload.get("model_type") != HUD_MODEL_TYPE:
            raise ValueError("unsupported PPO learner checkpoint")
        if payload.get("action_names") != list(ACTION_NAMES):
            raise ValueError("checkpoint action ordering differs from HCR")
        if not isinstance(payload.get("model_config"), dict) or not isinstance(payload.get("ppo_config"), dict):
            raise ValueError("checkpoint configurations must be dictionaries")
        _validate_finite_tree(payload)
        counters = {name: _integer(payload.get(name), name, minimum=0)
                    for name in ("policy_version", "optimizer_steps", "rollouts_processed", "transitions_processed")}
        if not isinstance(payload.get("model_state"), dict) or not isinstance(payload.get("optimizer_state"), dict):
            raise ValueError("checkpoint model and optimizer states are required")
        for key in ("shuffle_rng_state", "torch_cpu_rng_state"):
            state = payload.get(key)
            if not isinstance(state, Tensor) or state.dtype != torch.uint8 or state.ndim != 1:
                raise ValueError(f"invalid {key}")
        original_cpu_rng = torch.get_rng_state()
        try:
            model = HudImpalaActorCritic(HudPolicyConfig(**payload["model_config"]))
            model.load_state_dict(payload["model_state"], strict=True)
            trainer = cls(model, PPOConfig(**payload["ppo_config"]), device=device)
            if model.config.course_memory is not None:
                trainer.course_memory = CourseMemory.restore(payload.get('course_memory'))
            elif 'course_memory' in payload:
                raise ValueError('unexpected course memory for a legacy checkpoint')
            _validate_adam_state(payload["optimizer_state"], model, trainer.config)
            trainer.optimizer.load_state_dict(payload["optimizer_state"])
            _initialize_windowed_adam_state(trainer.optimizer, model)
            trainer.shuffle_generator.set_state(payload["shuffle_rng_state"])
            for name, value in counters.items():
                setattr(trainer, name, value)
            if restore_rng:
                torch.set_rng_state(payload["torch_cpu_rng_state"])
                if device == "mps" and payload.get("torch_mps_rng_state") is not None:
                    torch.mps.set_rng_state(payload["torch_mps_rng_state"])
            else:
                torch.set_rng_state(original_cpu_rng)
        except BaseException:
            torch.set_rng_state(original_cpu_rng)
            raise
        return trainer

    @classmethod
    def upgrade_checkpoint_for_telemetry(
        cls,
        path: str | Path,
        *,
        telemetry_dim: int,
        telemetry_hidden_dim: int = 64,
        telemetry_window: int = 1,
        course_memory: str | None = None,
        device: str = "cpu",
        restore_rng: bool = True,
    ) -> PPOTrainer:
        """Warm-start or widen a telemetry-enabled model losslessly from a checkpoint.

        Supports both visual-only -> telemetry (0 -> D) and telemetry widening
        (D_old -> D_new with D_new > D_old and matching telemetry_hidden_dim).
        Copies all existing weights and Adam moments, and zero-initializes only
        the newly added projection/input columns so step-0 predictions match.
        Widening a GRU preserves its window, existing input columns and Adam
        moments. Additional feature columns start at zero in both input layers.
        """
        base = cls.load_checkpoint(path, device=device, restore_rng=restore_rng)
        old_td = base.model.config.telemetry_dim
        if old_td >= telemetry_dim:
            raise ValueError("checkpoint telemetry_dim must be smaller than requested telemetry_dim")
        if old_td > 0 and base.model.config.telemetry_hidden_dim != telemetry_hidden_dim:
            raise ValueError("telemetry widening requires matching telemetry_hidden_dim")
        if old_td > 0 and base.model.config.telemetry_window != telemetry_window:
            raise ValueError('telemetry widening requires the same history window')
        if base.course_memory is not None:
            raise ValueError('cannot drop or remap existing course memory during a telemetry upgrade')
        upgraded_cfg = HudPolicyConfig(
            **{**asdict(base.model.config),
               "telemetry_dim": telemetry_dim,
               "telemetry_hidden_dim": telemetry_hidden_dim,
               "telemetry_window": telemetry_window, "course_memory": course_memory}
        )
        # Parameter initialization runs on CPU. It must not consume the resumed action RNG.
        with torch.random.fork_rng(devices=[]):
            upgraded_model = HudImpalaActorCritic(upgraded_cfg)
        upgraded_model = upgraded_model.to(device).eval()
        base_state = base.model.state_dict()
        input_weights = {'telemetry_encoder.0.weight', 'telemetry_gru.weight_ih_l0'}
        if old_td == 0:
            missing, unexpected = upgraded_model.load_state_dict(base_state, strict=False)
            if unexpected or not all(name.startswith(("telemetry_encoder.", "telemetry_gru.")) for name in missing):
                raise ValueError("unexpected parameter mismatch during telemetry upgrade")
        else:
            widened_state = {}
            for name, tensor in base_state.items():
                if name in input_weights:
                    new_w = tensor.new_zeros((tensor.size(0), tensor.size(1) + telemetry_dim - old_td))
                    new_w[:, :tensor.size(1)] = tensor
                    widened_state[name] = new_w
                else:
                    widened_state[name] = tensor
            upgraded_model.load_state_dict(widened_state, strict=True)
        trainer = cls(upgraded_model, base.config, device=device)
        trainer.shuffle_generator.set_state(base.shuffle_generator.get_state())
        trainer.policy_version = base.policy_version
        trainer.optimizer_steps = base.optimizer_steps
        trainer.rollouts_processed = base.rollouts_processed
        trainer.transitions_processed = base.transitions_processed
        # The residual encoder has a GRU hidden prefix before the raw input columns.
        old_params_by_name = dict(base.model.named_parameters())
        old_state = base.optimizer.state
        if old_state:
            sample_step = next(iter(old_state.values()))["step"]
            for name, param in trainer.model.named_parameters():
                old_param = old_params_by_name.get(name)
                if old_param is not None and old_param in old_state:
                    entry = old_state[old_param]
                    if old_td > 0 and name in input_weights:
                        new_entry = {"step": entry["step"].detach().clone()}
                        for moment_key in ("exp_avg", "exp_avg_sq"):
                            buf = torch.zeros_like(param, device=device)
                            buf[:, :old_param.size(1)] = entry[moment_key].detach().to(device)
                            new_entry[moment_key] = buf
                        trainer.optimizer.state[param] = new_entry
                    else:
                        trainer.optimizer.state[param] = {
                            k: v.detach().clone().to(device if k != "step" else v.device)
                            for k, v in entry.items()
                        }
                else:
                    trainer.optimizer.state[param] = {
                        "step": torch.zeros_like(sample_step),
                        "exp_avg": torch.zeros_like(param, device=device),
                        "exp_avg_sq": torch.zeros_like(param, device=device),
                    }
        return trainer


__all__ = ["PPOConfig", "PPOTrainer", "RolloutBatch", "compute_gae"]
