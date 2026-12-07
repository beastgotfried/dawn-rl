"""Frozen-CNN + Frozen-Policy-Head residual PPO trainer on the synthetic HCR1 simulator.

Repairs all P0/P1 sim-to-real hazards:
- Freezes BOTH the visual CNN (`encoder`, `embedding`, `fuel_encoder`,
  `rpm_encoder`, `mlp`) AND `policy_head` (`1,626,227` params bit-for-bit
  untouched), training ONLY `telemetry_encoder` + `value_head` (`10,049` params).
- Anchors visual features to `visual_bank_mean` + tiny per-step jitter (never
  an episode-constant random frame).
- Applies real-HCR1 anchor KL regularization (`KL(pi_base || pi_theta)` on real
  `events.jsonl` telemetry), L2 weight anchoring, and a residual output norm cap
  so `telemetry_encoder` never drowns out real CNN lookahead.
- Preserves all 54 Adam second-moment (`exp_avg_sq`) tensors when saving
  live-compatible checkpoints so `dawn_rl.live_cli train --resume` never suffers
  step-0 Adam shock on the 1.62M visual CNN weights.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any, Callable

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn

from ..hud_observations import HudCalibration, HudObservationBuilder
from ..hud_policy import (
    DECISION_MODULES,
    HudImpalaActorCritic,
    SYNTHETIC_DECISION_MODULES,
    VISUAL_BACKBONE_MODULES,
)
from ..pose_vision import estimate as estimate_pose
from ..ppo import PPOTrainer
from ..telemetry import DrivingTelemetryTracker, TELEMETRY_V8_DIM
from .env import SyntheticHcrEnv
from .physics import HcrPhysicsConfig, load_physics_config
from .terrain import CURRICULUM_MODES


DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parents[3]
    / "artifacts" / "hcr-10hz-037-v8-upgraded" / "checkpoint-policy-409.pt"
)
DEFAULT_REAL_FRAMES_DIR = (
    Path(__file__).resolve().parents[3]
    / "artifacts" / "hcr-10hz-030" / "trajectory-evidence"
)
DEFAULT_REAL_EVENTS_PATH = (
    Path(__file__).resolve().parents[3]
    / "artifacts" / "hcr-10hz-037-v8-upgraded" / "events.jsonl"
)


@dataclass
class SyntheticTrainConfig:
    checkpoint_path: str = str(DEFAULT_CHECKPOINT_PATH)
    output_dir: str = "artifacts/hcr-sim-repaired-001"
    physics_config_path: str | None = None
    reward_config_path: str | None = None
    engine: str = "box2d"
    mode: str = "real_700_840_curriculum"
    updates: int = 180
    steps_per_update: int = 2048
    max_episode_seconds: float = 90.0
    difficulty_scale: float = 1.0
    domain_randomization: bool = True
    domain_randomization_strength: float = 0.12
    action_delay: bool = True
    telemetry_noise: bool = True
    monotone_odometer: bool = False
    grounded_low_speed_brake_cost_per_second: float = 0.0
    planted_uphill_coast_cost_per_second: float = 0.0
    nosedive_non_gas_cost_per_second: float = 0.0
    backflip_non_brake_cost_per_second: float = 0.0
    low_progress_stall_cost_per_second: float = 0.0
    detach_value_from_telemetry: bool = True
    freeze_policy_head: bool = True
    policy_head_lr_scale: float = 0.1
    learning_rate: float = 1.0e-4
    gamma: float = 0.992
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    entropy_coef: float = 0.015
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatch_size: int = 256
    target_kl: float = 0.015
    beta_anchor_kl: float = 0.02
    beta_tel_l2: float = 2.0e-4
    max_telemetry_norm: float = 8.0
    visual_prior_scale: float = 0.35
    visual_bank_sample_blend: float = 0.0
    visual_feature_noise_std: float = 0.05
    real_frames_dir: str = str(DEFAULT_REAL_FRAMES_DIR)
    real_events_path: str = str(DEFAULT_REAL_EVENTS_PATH)
    max_real_bank_frames: int = 120
    max_real_anchor_rows: int = 2048
    device: str = "cpu"
    seed: int = 42


def _modules_sha256(model: HudImpalaActorCritic, modules: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state.keys()):
        if any(name.startswith(f"{mod}.") for mod in modules):
            h.update(name.encode("utf-8"))
            h.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _visual_backbone_sha256(model: HudImpalaActorCritic) -> str:
    return _modules_sha256(model, VISUAL_BACKBONE_MODULES)


def _visual_state_bucket(
    *,
    airborne: bool = False,
    slope_under_deg: float | None = None,
) -> str:
    if airborne:
        return "airborne"
    if slope_under_deg is None:
        return "flat"
    if slope_under_deg >= 12.0:
        return "steep_uphill"
    if slope_under_deg >= 4.0:
        return "uphill"
    if slope_under_deg <= -6.0:
        return "downhill"
    return "flat"


def _bucket_from_telemetry(tel: np.ndarray) -> str:
    if tel.shape[0] >= 24 and float(tel[23]) > 0.5:
        airborne = float(tel[16]) > 0.5
        slope_deg = float(tel[20]) * 45.0
        return _visual_state_bucket(airborne=airborne, slope_under_deg=slope_deg)
    return "flat"


def build_real_visual_feature_bank(
    model: HudImpalaActorCritic,
    *,
    frames_dir: str | Path | None = None,
    max_frames: int = 120,
    device: str = "cpu",
) -> tuple[Tensor, dict[str, Any]]:
    """Extract 128-dim visual features + physical state buckets from real HCR1 4-frame stacks."""
    hidden_dim = model.config.hidden_dim
    root = Path(frames_dir) if frames_dir is not None else DEFAULT_REAL_FRAMES_DIR
    pngs: list[Path] = []
    if root.exists():
        pngs = sorted(root.rglob("frame-*.png"))
    if not pngs:
        return torch.zeros((1, hidden_dim), dtype=torch.float32), {
            "source": "zero_anchor_fallback",
            "frame_count": 0,
            "state_buckets": {},
        }

    # Build chronological 4-frame stacks within each collection folder when available
    groups: dict[Path, list[Path]] = {}
    for p in pngs:
        groups.setdefault(p.parent, []).append(p)

    cal = HudCalibration(
        screen_width=1200,
        screen_height=540,
        fuel_roi=(170, 6, 314, 39),
        rpm_roi=(460, 400, 615, 538),
    )
    builder = HudObservationBuilder(cal)
    feats: list[Tensor] = []
    buckets: dict[str, list[int]] = {
        "airborne": [],
        "steep_uphill": [],
        "uphill": [],
        "downhill": [],
        "flat": [],
    }
    used = 0
    model.eval()
    with torch.inference_mode():
        for folder in sorted(groups.keys()):
            files = groups[folder]
            step = max(1, len(files) // max(1, max_frames // max(1, len(groups))))
            for idx in range(0, len(files), step):
                if used >= max_frames:
                    break
                # Stack up to 4 chronological frames ending at idx
                win = files[max(0, idx - 3) : idx + 1]
                try:
                    obs = None
                    last_img = None
                    for k, fp in enumerate(win):
                        img = Image.open(fp).convert("RGB")
                        if img.size != (1200, 540):
                            img = img.resize((1200, 540), Image.Resampling.BILINEAR)
                        last_img = img
                        if k == 0:
                            obs = builder.reset(img, timestamp_seconds=float(k) * 0.033, sequence_id=k + 1)
                        else:
                            obs = builder.append(img, timestamp_seconds=float(k) * 0.033, sequence_id=k + 1)
                    if obs is None:
                        continue
                    batch = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in obs.items()}
                    vfeat = model.encode_visual(batch).detach().cpu()
                    if bool(torch.isfinite(vfeat).all()):
                        bname = "flat"
                        if last_img is not None:
                            try:
                                rgb_arr = np.asarray(last_img, dtype=np.uint8)
                                pose_res = estimate_pose(rgb_arr, known_gameplay=True)
                                ginfo = pose_res.get("ground") if pose_res.get("pose_accepted") else None
                                if isinstance(ginfo, dict) and ginfo.get("ground_valid"):
                                    bname = _visual_state_bucket(
                                        airborne=bool(ginfo.get("airborne")),
                                        slope_under_deg=ginfo.get("terrain_slope_under_deg"),
                                    )
                            except Exception:
                                bname = "flat"
                        buckets[bname].append(used)
                        feats.append(vfeat)
                        used += 1
                except Exception:
                    continue
            if used >= max_frames:
                break

    if not feats:
        return torch.zeros((1, hidden_dim), dtype=torch.float32), {
            "source": "zero_anchor_fallback",
            "frame_count": 0,
            "state_buckets": {},
        }
    bank = torch.cat(feats, dim=0).contiguous()
    return bank, {
        "source": str(root),
        "frame_count": used,
        "feature_mean_norm": float(bank.norm(dim=-1).mean().item()),
        "feature_std": float(bank.std().item()),
        "state_buckets": buckets,
        "state_bucket_counts": {k: len(v) for k, v in buckets.items()},
    }


def load_real_telemetry_anchor_buffer(
    events_path: str | Path | list[str | Path] | tuple[str | Path, ...] | None,
    *,
    max_rows: int = 2048,
    telemetry_dim: int = TELEMETRY_V8_DIM,
) -> Tensor | None:
    """Reconstruct real causal telemetry vectors from one or more live HCR1 events.jsonl files."""
    if events_path is None:
        return None
    if isinstance(events_path, (list, tuple)):
        candidates = [Path(item) for item in events_path if str(item).strip()]
    else:
        raw = str(events_path).strip()
        if not raw:
            return None
        candidates = [Path(part.strip()) for part in raw.split(",") if part.strip()]
    paths = [p for p in candidates if p.exists()]
    if not paths:
        return None
    tracker = DrivingTelemetryTracker(dim=telemetry_dim)
    rows: list[np.ndarray] = []
    for p in paths:
        with p.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("event") != "transition":
                    continue
                if ev.get("episode_transition_index") == 0:
                    tracker.reset({
                        "distance_m": ev.get("distance_m", 0.0),
                        "outcome_observation_captured_at": ev.get("outcome_observation_captured_at", 0.0),
                        "reward_deferred": False,
                    })
                act = ev.get("action")
                if act in (0, 1, 2):
                    vec = tracker.update(int(act), ev)
                    rows.append(vec)
    if not rows:
        return None
    if len(rows) > max_rows:
        stride = max(1, len(rows) // max_rows)
        rows = rows[::stride][:max_rows]
    return torch.from_numpy(np.stack(rows, axis=0).astype(np.float32))


def _anchor_kl_row_weights(tel: Tensor) -> Tensor:
    """Return per-row anchor KL weights (0.0 on known-bad crest/stagnation failure states, 1.0 elsewhere).

    Prevents KL(pi_base || pi_theta) from pulling telemetry_encoder back toward
    the base checkpoint's crest-lip braking or steep-hill stall coasting while
    keeping full KL anchoring across all healthy driving states.
    """
    n = tel.shape[0]
    if n == 0 or tel.shape[1] < 24:
        return torch.ones(n, dtype=torch.float32)
    ang_deg = torch.rad2deg(torch.atan2(tel[:, 0], tel[:, 1]))
    omega_deg_s = tel[:, 2] * 180.0
    pose_ok = tel[:, 4] > 0.5
    no_prog_s = tel[:, 10] * 5.0
    sl_u = tel[:, 20] * 45.0
    sl_a = tel[:, 21] * 45.0
    pvt_deg = tel[:, 22] * 90.0
    ground_ok = tel[:, 23] > 0.5
    airborne = tel[:, 16] > 0.5
    downhill_crest = (sl_u <= -8.0) | (sl_a <= -18.0)
    steep_drop = (sl_u <= -12.0) | (sl_a <= -22.0)
    downhill_drop = (sl_u <= -10.0) | (sl_a <= -12.0)

    crest_drop_pd = (
        ground_ok & pose_ok & downhill_drop & (
            ((ang_deg > -22.0) & (ang_deg <= 26.0) & (omega_deg_s <= -30.0))
            | ((ang_deg > 26.0) & (ang_deg <= 42.0) & (omega_deg_s <= -45.0))
        )
    )
    if tel.shape[1] >= 27:
        fc = tel[:, 24] * 4.0
        crest_overhang = (
            ground_ok & pose_ok & (fc >= 0.85) & (ang_deg >= -22.0) & (ang_deg <= 36.0) & (
                (downhill_crest & (omega_deg_s < 100.0))
                | (steep_drop & (omega_deg_s < 115.0))
            )
        )
        steep_planted_uphill = (
            ground_ok & pose_ok & (~airborne)
            & (
                (sl_u >= 18.0)
                | ((sl_u >= 16.0) & (sl_a <= -4.0))
            )
            & (ang_deg >= 10.0) & (ang_deg <= 62.0)
            & (omega_deg_s < 90.0)
            & (fc < 0.95)
            & (pvt_deg.abs() < 16.0)
        )
        steep_uphill_wheelie = (
            ground_ok & pose_ok
            & (sl_a >= 20.0)
            & ((fc >= 1.35) | airborne)
            & (ang_deg >= 48.0) & (ang_deg <= 115.0)
            & (omega_deg_s >= -100.0)
        )
    else:
        crest_overhang = torch.zeros(n, dtype=torch.bool)
        steep_planted_uphill = torch.zeros(n, dtype=torch.bool)
        steep_uphill_wheelie = torch.zeros(n, dtype=torch.bool)
    high_ang_rapid_pd = (
        pose_ok
        & (ang_deg >= 35.0) & (ang_deg <= 68.0)
        & (omega_deg_s <= -135.0)
    )
    explosive_pitch_up = (
        pose_ok
        & (ang_deg >= 18.0) & (ang_deg <= 115.0)
        & (omega_deg_s >= 160.0)
        & ((ang_deg + 0.12 * omega_deg_s) >= 58.0)
    )
    extreme_backflip = (
        pose_ok
        & (ang_deg >= 72.0) & (ang_deg <= 115.0)
        & (omega_deg_s >= -45.0)
    )
    stagnation = (no_prog_s >= 2.0) & ((~pose_ok) | (ang_deg.abs() < 62.0))
    valley_runup = ground_ok & pose_ok & (~airborne) & (sl_u <= -5.0) & (sl_a >= 15.0) & (ang_deg < 30.0)
    masked = (
        crest_drop_pd | crest_overhang | steep_planted_uphill | stagnation | valley_runup
        | steep_uphill_wheelie | explosive_pitch_up | extreme_backflip | high_ang_rapid_pd
    )
    weights = (~masked).to(dtype=torch.float32)
    if float(weights.sum().item()) < 16.0:
        return torch.ones(n, dtype=torch.float32)
    return weights


def _compute_gae(
    rewards: Tensor, values: Tensor, next_values: Tensor,
    terminated: Tensor, truncated: Tensor,
    gamma: float, gae_lambda: float,
) -> tuple[Tensor, Tensor]:
    size = rewards.numel()
    advantages = torch.zeros(size, dtype=torch.float32)
    last_gae = 0.0
    for idx in range(size - 1, -1, -1):
        not_terminal = 0.0 if bool(terminated[idx].item()) else 1.0
        not_boundary = 0.0 if bool(terminated[idx].item() or truncated[idx].item()) else 1.0
        delta = rewards[idx].item() + gamma * next_values[idx].item() * not_terminal - values[idx].item()
        last_gae = delta + gamma * gae_lambda * not_boundary * last_gae
        advantages[idx] = last_gae
    returns = advantages + values
    return advantages, returns


class FrozenVisualSyntheticTrainer:
    """Repaired frozen-CNN + frozen-policy-head residual PPO trainer."""

    def __init__(
        self,
        config: SyntheticTrainConfig,
        *,
        physics_config: HcrPhysicsConfig | None = None,
    ) -> None:
        self.config = config
        self.device = config.device
        self.rng = random.Random(config.seed)
        torch.manual_seed(config.seed)

        self.base_trainer = PPOTrainer.load_checkpoint(
            config.checkpoint_path,
            device=self.device,
        )
        self.model: HudImpalaActorCritic = self.base_trainer.model
        if self.model.config.telemetry_dim <= 0:
            raise ValueError("checkpoint must have telemetry_dim > 0 for frozen-CNN decision training")

        # P0-2: Snapshot ALL base Adam moments BEFORE any synthetic update
        self._base_adam_state: dict[str, dict[str, Tensor]] = {
            name: {k: v.detach().cpu().clone() for k, v in self.base_trainer.optimizer.state[param].items()}
            for name, param in self.model.named_parameters()
            if param in self.base_trainer.optimizer.state
        }

        self._trainable_modules = (
            SYNTHETIC_DECISION_MODULES if config.freeze_policy_head else DECISION_MODULES
        )
        self._frozen_modules = (
            VISUAL_BACKBONE_MODULES + (("policy_head",) if config.freeze_policy_head else ())
        )
        self.param_counts = self.model.set_visual_backbone_frozen(
            True, freeze_policy_head=config.freeze_policy_head,
        )
        self.initial_visual_sha256 = _visual_backbone_sha256(self.model)
        self.initial_frozen_sha256 = _modules_sha256(self.model, self._frozen_modules)

        # Snapshot initial telemetry_encoder params for L2 anchor regularization
        self._base_tel_params: dict[str, Tensor] = {
            name: param.detach().clone().to(self.device)
            for name, param in self.model.named_parameters()
            if name.startswith("telemetry_encoder.")
        }

        if config.freeze_policy_head:
            opt_groups: list[dict[str, Any]] = [{
                "params": self.model.decision_parameters(freeze_policy_head=True),
                "lr": config.learning_rate,
            }]
        else:
            core_params = self.model.decision_parameters(freeze_policy_head=True)
            head_params = list(self.model.policy_head.parameters())
            opt_groups = [
                {"params": core_params, "lr": config.learning_rate},
                {"params": head_params, "lr": config.learning_rate * float(config.policy_head_lr_scale)},
            ]
        self.decision_optimizer = torch.optim.Adam(opt_groups, eps=1e-5)
        self.sim_critic: nn.Sequential | None = None
        self.sim_critic_optimizer: torch.optim.Adam | None = None
        if config.detach_value_from_telemetry:
            tel_dim = self.model.config.telemetry_dim
            self.sim_critic = nn.Sequential(
                nn.Linear(tel_dim, 64),
                nn.Tanh(),
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, 1),
            ).to(self.device)
            self.sim_critic_optimizer = torch.optim.Adam(self.sim_critic.parameters(), lr=5.0e-4, eps=1e-5)
        self.visual_bank, self.visual_bank_info = build_real_visual_feature_bank(
            self.model,
            frames_dir=config.real_frames_dir,
            max_frames=config.max_real_bank_frames,
            device=self.device,
        )
        self.visual_bank_scaled = self.visual_bank * float(config.visual_prior_scale)
        self.visual_bank_mean = self.visual_bank_scaled.mean(dim=0, keepdim=True)
        raw_buckets = self.visual_bank_info.get("state_buckets") or {}
        self._visual_bucket_indices: dict[str, list[int]] = {
            k: list(v) for k, v in raw_buckets.items() if isinstance(v, list) and len(v) >= 2
        }
        self._visual_bucket_means: dict[str, Tensor] = {
            k: self.visual_bank_scaled[v].mean(dim=0, keepdim=True)
            for k, v in self._visual_bucket_indices.items()
        }

        # Real HCR1 telemetry anchor buffer for KL(pi_base || pi_theta) regularization
        self.real_anchor_tel = load_real_telemetry_anchor_buffer(
            config.real_events_path,
            max_rows=config.max_real_anchor_rows,
            telemetry_dim=self.model.config.telemetry_dim,
        )
        self.real_anchor_visual: Tensor | None = None
        self.real_anchor_ref_log_probs: Tensor | None = None
        self.real_anchor_weights: Tensor | None = None
        self.initial_action_prior: dict[str, Any] = {}
        if self.real_anchor_tel is not None and self.real_anchor_tel.shape[0] > 0:
            self.real_anchor_weights = _anchor_kl_row_weights(self.real_anchor_tel)
            n_anchor = self.real_anchor_tel.shape[0]
            if config.visual_bank_sample_blend > 0.0 and self.visual_bank_scaled.shape[0] > 1:
                bank_n = self.visual_bank_scaled.shape[0]
                blend = min(1.0, max(0.0, float(config.visual_bank_sample_blend)))
                vis_rows: list[Tensor] = []
                tel_np = self.real_anchor_tel.numpy()
                for i_row in range(n_anchor):
                    bname = _bucket_from_telemetry(tel_np[i_row])
                    b_idxs = self._visual_bucket_indices.get(bname)
                    if b_idxs:
                        pick = b_idxs[i_row % len(b_idxs)]
                        b_mean = self._visual_bucket_means[bname]
                    else:
                        pick = i_row % bank_n
                        b_mean = self.visual_bank_mean
                    vis_rows.append(
                        ((1.0 - blend) * b_mean + blend * self.visual_bank_scaled[pick : pick + 1]).clamp_min(0.0)
                    )
                self.real_anchor_visual = torch.cat(vis_rows, dim=0).contiguous()
            else:
                self.real_anchor_visual = self.visual_bank_mean.expand(n_anchor, -1).contiguous()
            self.model.eval()
            with torch.inference_mode():
                ref_logits, _ = self.model.forward_from_visual_features(
                    self.real_anchor_visual.to(self.device),
                    self.real_anchor_tel.to(self.device),
                    max_telemetry_norm=config.max_telemetry_norm,
                )
                ref_lp = torch.log_softmax(ref_logits, dim=-1)
                self.real_anchor_ref_log_probs = ref_lp.detach().cpu()
                ref_probs = torch.softmax(ref_logits, dim=-1).mean(dim=0).detach().cpu().tolist()
                ref_ent = float(torch.distributions.Categorical(logits=ref_logits).entropy().mean().item())
                self.initial_action_prior = {
                    "coast": round(float(ref_probs[0]), 4),
                    "accelerate": round(float(ref_probs[1]), 4),
                    "brake_reverse": round(float(ref_probs[2]), 4),
                    "entropy": round(ref_ent, 4),
                }

        resolved_physics = (
            physics_config if physics_config is not None
            else load_physics_config(config.physics_config_path)
        )
        self.env = SyntheticHcrEnv(
            physics_config=resolved_physics,
            reward_config_path=config.reward_config_path,
            telemetry_dim=self.model.config.telemetry_dim,
            engine=config.engine,
            mode=config.mode,
            max_episode_seconds=config.max_episode_seconds,
            difficulty_scale=config.difficulty_scale,
            domain_randomization=config.domain_randomization,
            domain_randomization_strength=config.domain_randomization_strength,
            action_delay=config.action_delay,
            telemetry_noise=config.telemetry_noise,
            monotone_odometer=config.monotone_odometer,
            grounded_low_speed_brake_cost_per_second=config.grounded_low_speed_brake_cost_per_second,
            planted_uphill_coast_cost_per_second=config.planted_uphill_coast_cost_per_second,
            nosedive_non_gas_cost_per_second=config.nosedive_non_gas_cost_per_second,
            backflip_non_brake_cost_per_second=config.backflip_non_brake_cost_per_second,
            low_progress_stall_cost_per_second=config.low_progress_stall_cost_per_second,
            seed=config.seed,
        )
        self.history: list[dict[str, Any]] = []
        self.shuffle_gen = torch.Generator(device="cpu")
        self.shuffle_gen.manual_seed(config.seed)

    def _sample_step_visual_anchor(self, telemetry: np.ndarray | None = None) -> Tensor:
        """Sample a state-conditioned real-manifold visual anchor matching current slope/airborne regime."""
        blend = min(1.0, max(0.0, float(self.config.visual_bank_sample_blend)))
        if blend > 0.0 and self.visual_bank_scaled.shape[0] > 1:
            bname = _bucket_from_telemetry(telemetry) if telemetry is not None else "flat"
            b_idxs = self._visual_bucket_indices.get(bname)
            if b_idxs:
                idx = b_idxs[self.rng.randrange(len(b_idxs))]
                b_mean = self._visual_bucket_means[bname]
            else:
                idx = self.rng.randrange(self.visual_bank_scaled.shape[0])
                b_mean = self.visual_bank_mean
            base = (1.0 - blend) * b_mean + blend * self.visual_bank_scaled[idx : idx + 1]
            if self.config.visual_feature_noise_std > 0.0:
                base = base + torch.randn_like(base) * self.config.visual_feature_noise_std
            return base.clamp_min(0.0)
        base = self.visual_bank_mean
        if self.config.visual_feature_noise_std > 0.0:
            return base + torch.randn_like(base) * self.config.visual_feature_noise_std
        return base.clone()

    def predict_action(
        self,
        telemetry: np.ndarray,
        *,
        visual_anchor: Tensor | None = None,
        deterministic: bool = False,
    ) -> dict[str, Any]:
        """Fast single-step policy inference using frozen visual features + telemetry."""
        self.model.eval()
        vfeat = (visual_anchor if visual_anchor is not None else self.visual_bank_mean).to(self.device)
        tel_t = torch.from_numpy(np.asarray(telemetry, dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits, value = self.model.forward_from_visual_features(
                vfeat, tel_t, max_telemetry_norm=self.config.max_telemetry_norm,
            )
            if self.sim_critic is not None:
                value = self.sim_critic(tel_t).squeeze(-1)
            probs = torch.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(logits=logits)
            action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
            log_prob = dist.log_prob(action)
        return {
            "action": int(action.item()),
            "probs": [float(x) for x in probs[0].detach().cpu().tolist()],
            "value": float(value[0].item()),
            "log_prob": float(log_prob[0].item()),
        }

    def collect_rollout(self, target_steps: int) -> tuple[dict[str, Tensor], list[dict[str, Any]]]:
        """Collect synthetic episodes until target_steps transitions."""
        self.model.eval()
        vfeats: list[Tensor] = []
        tels: list[np.ndarray] = []
        actions: list[int] = []
        rewards: list[float] = []
        values: list[float] = []
        next_values: list[float] = []
        log_probs: list[float] = []
        terminateds: list[bool] = []
        truncateds: list[bool] = []
        episodes: list[dict[str, Any]] = []

        tel, _ = self.env.reset()
        while len(actions) < target_steps:
            step_vfeat = self._sample_step_visual_anchor(tel)
            pred = self.predict_action(tel, visual_anchor=step_vfeat, deterministic=False)
            next_tel, rew, term, trunc, info = self.env.step(pred["action"])

            if term:
                next_val = 0.0
            else:
                next_pred = self.predict_action(next_tel, visual_anchor=self.visual_bank_mean, deterministic=True)
                next_val = next_pred["value"]

            vfeats.append(step_vfeat.squeeze(0).detach().cpu())
            tels.append(tel)
            actions.append(pred["action"])
            rewards.append(rew)
            values.append(pred["value"])
            next_values.append(next_val)
            log_probs.append(pred["log_prob"])
            terminateds.append(term)
            truncateds.append(trunc)

            if term or trunc:
                episodes.append(dict(info["episode_summary"]))
                tel, _ = self.env.reset()
            else:
                tel = next_tel

        if not terminateds[-1] and not truncateds[-1]:
            truncateds[-1] = True

        batch = {
            "visual_features": torch.stack(vfeats, dim=0),
            "telemetry": torch.from_numpy(np.stack(tels, axis=0).astype(np.float32)),
            "actions": torch.tensor(actions, dtype=torch.long),
            "rewards": torch.tensor(rewards, dtype=torch.float32),
            "values": torch.tensor(values, dtype=torch.float32),
            "next_values": torch.tensor(next_values, dtype=torch.float32),
            "old_log_probs": torch.tensor(log_probs, dtype=torch.float32),
            "terminated": torch.tensor(terminateds, dtype=torch.bool),
            "truncated": torch.tensor(truncateds, dtype=torch.bool),
        }
        return batch, episodes

    def ppo_update_decision_only(self, batch: dict[str, Tensor]) -> dict[str, Any]:
        """Run one anchored PPO update strictly over trainable decision parameters."""
        cfg = self.config
        size = batch["actions"].numel()
        advantages, returns = _compute_gae(
            batch["rewards"], batch["values"], batch["next_values"],
            batch["terminated"], batch["truncated"],
            cfg.gamma, cfg.gae_lambda,
        )
        if size > 1:
            advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)

        vf_all = batch["visual_features"].to(self.device)
        tel_all = batch["telemetry"].to(self.device)
        act_all = batch["actions"].to(self.device)
        old_lp_all = batch["old_log_probs"].to(self.device)
        ret_all = returns.to(self.device)
        adv_all = advantages.to(self.device)

        self.model.eval()
        with torch.inference_mode():
            ref_logits, _ = self.model.forward_from_visual_features(
                vf_all, tel_all, max_telemetry_norm=cfg.max_telemetry_norm,
            )
            ref_log_probs = torch.log_softmax(ref_logits, dim=-1)

        self.model.set_visual_backbone_frozen(True, freeze_policy_head=cfg.freeze_policy_head)
        for mod_name in self._trainable_modules:
            mod = getattr(self.model, mod_name, None)
            if mod is not None:
                mod.train()

        metrics_rows: list[dict[str, float]] = []
        epochs_completed = 0
        early_stop_kl: float | None = None
        dec_params = self.model.decision_parameters(freeze_policy_head=cfg.freeze_policy_head)

        anchor_tel_dev = self.real_anchor_tel.to(self.device) if self.real_anchor_tel is not None else None
        anchor_vis_dev = self.real_anchor_visual.to(self.device) if self.real_anchor_visual is not None else None
        anchor_ref_dev = self.real_anchor_ref_log_probs.to(self.device) if self.real_anchor_ref_log_probs is not None else None
        anchor_w_dev = self.real_anchor_weights.to(self.device) if self.real_anchor_weights is not None else None

        for _epoch in range(cfg.epochs):
            order = torch.randperm(size, generator=self.shuffle_gen)
            for start in range(0, size, cfg.minibatch_size):
                idx = order[start : start + cfg.minibatch_size].to(self.device)
                if cfg.detach_value_from_telemetry and self.model.telemetry_encoder is not None:
                    tel_out = self.model.telemetry_encoder(tel_all[idx])
                    if cfg.max_telemetry_norm is not None and cfg.max_telemetry_norm > 0.0:
                        norms = tel_out.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                        tel_out = tel_out * (cfg.max_telemetry_norm / norms).clamp_max(1.0)
                    features = vf_all[idx] + tel_out
                    logits = self.model.policy_head(features)
                    # Stop value_loss gradients from leaking into telemetry_encoder (prevents
                    # -value_head.weight from pushing frozen policy_head toward BRAKE on low-V states).
                    vals = self.model.value_head(features.detach()).squeeze(-1)
                else:
                    logits, vals = self.model.forward_from_visual_features(
                        vf_all[idx], tel_all[idx], max_telemetry_norm=cfg.max_telemetry_norm,
                    )
                dist = torch.distributions.Categorical(logits=logits)
                new_lp = dist.log_prob(act_all[idx])
                entropy = dist.entropy().mean()

                log_ratio = new_lp - old_lp_all[idx]
                ratio = log_ratio.exp()
                unclipped = -adv_all[idx] * ratio
                clipped = -adv_all[idx] * ratio.clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                policy_loss = torch.maximum(unclipped, clipped).mean()
                value_loss = 0.5 * (vals - ret_all[idx]).square().mean()

                if self.sim_critic is not None and self.sim_critic_optimizer is not None:
                    sim_vals = self.sim_critic(tel_all[idx]).squeeze(-1)
                    sim_vloss = 0.5 * (sim_vals - ret_all[idx]).square().mean()
                    self.sim_critic_optimizer.zero_grad(set_to_none=True)
                    sim_vloss.backward()
                    torch.nn.utils.clip_grad_norm_(self.sim_critic.parameters(), cfg.max_grad_norm)
                    self.sim_critic_optimizer.step()
                    reported_vloss = float(sim_vloss.detach().item())
                else:
                    reported_vloss = float(value_loss.detach().item())

                # P0-1 anchor KL regularization on real HCR1 telemetry states
                anchor_kl_val = torch.tensor(0.0, device=self.device)
                if (
                    cfg.beta_anchor_kl > 0.0
                    and anchor_tel_dev is not None
                    and anchor_vis_dev is not None
                    and anchor_ref_dev is not None
                ):
                    a_n = anchor_tel_dev.shape[0]
                    a_bs = min(cfg.minibatch_size, a_n)
                    a_idx = torch.randint(0, a_n, (a_bs,), generator=self.shuffle_gen).to(self.device)
                    a_logits, _ = self.model.forward_from_visual_features(
                        anchor_vis_dev[a_idx], anchor_tel_dev[a_idx],
                        max_telemetry_norm=cfg.max_telemetry_norm,
                    )
                    a_cur_lp = torch.log_softmax(a_logits, dim=-1)
                    a_ref_lp = anchor_ref_dev[a_idx]
                    per_row_kl = (a_ref_lp.exp() * (a_ref_lp - a_cur_lp)).sum(dim=-1).clamp_min(0.0)
                    if anchor_w_dev is not None:
                        w_sub = anchor_w_dev[a_idx]
                        w_sum = w_sub.sum().clamp_min(1.0)
                        anchor_kl_val = (per_row_kl * w_sub).sum() / w_sum
                    else:
                        anchor_kl_val = per_row_kl.mean()

                # P0-1 L2 anchor on telemetry_encoder weights toward base checkpoint
                tel_l2_val = torch.tensor(0.0, device=self.device)
                if cfg.beta_tel_l2 > 0.0:
                    for name, param in self.model.named_parameters():
                        if name in self._base_tel_params:
                            tel_l2_val = tel_l2_val + (param - self._base_tel_params[name]).square().sum()

                loss = (
                    policy_loss
                    + cfg.value_coef * value_loss
                    - cfg.entropy_coef * entropy
                    + cfg.beta_anchor_kl * anchor_kl_val
                    + cfg.beta_tel_l2 * tel_l2_val
                )

                self.decision_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(dec_params, cfg.max_grad_norm).item())
                self.decision_optimizer.step()

                metrics_rows.append({
                    "loss": float(loss.detach().item()),
                    "policy_loss": float(policy_loss.detach().item()),
                    "value_loss": reported_vloss,
                    "entropy": float(entropy.detach().item()),
                    "anchor_kl": float(anchor_kl_val.detach().item()),
                    "clip_fraction": float(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()),
                    "grad_norm": grad_norm,
                })
            epochs_completed += 1

            self.model.eval()
            with torch.inference_mode():
                cur_logits, _ = self.model.forward_from_visual_features(
                    vf_all, tel_all, max_telemetry_norm=cfg.max_telemetry_norm,
                )
                cur_log_probs = torch.log_softmax(cur_logits, dim=-1)
                exact_kl = float(
                    (ref_log_probs.exp() * (ref_log_probs - cur_log_probs))
                    .sum(dim=-1).clamp_min(0.0).mean().item()
                )
            for mod_name in self._trainable_modules:
                mod = getattr(self.model, mod_name, None)
                if mod is not None:
                    mod.train()
            if cfg.target_kl > 0.0 and exact_kl > cfg.target_kl:
                early_stop_kl = exact_kl
                break

        self.model.eval()
        with torch.inference_mode():
            cur_logits, _ = self.model.forward_from_visual_features(
                vf_all, tel_all, max_telemetry_norm=cfg.max_telemetry_norm,
            )
            cur_log_probs = torch.log_softmax(cur_logits, dim=-1)
            final_exact_kl = float(
                (ref_log_probs.exp() * (ref_log_probs - cur_log_probs))
                .sum(dim=-1).clamp_min(0.0).mean().item()
            )
            # Full-buffer anchor KL vs base checkpoint
            full_anchor_kl = 0.0
            if anchor_tel_dev is not None and anchor_vis_dev is not None and anchor_ref_dev is not None:
                a_logits, _ = self.model.forward_from_visual_features(
                    anchor_vis_dev, anchor_tel_dev,
                    max_telemetry_norm=cfg.max_telemetry_norm,
                )
                a_cur_lp = torch.log_softmax(a_logits, dim=-1)
                full_anchor_kl = float(
                    (anchor_ref_dev.exp() * (anchor_ref_dev - a_cur_lp))
                    .sum(dim=-1).clamp_min(0.0).mean().item()
                )

        # Verify ALL frozen parameters (visual CNN + policy_head if frozen) are 100% bit-exact
        after_frozen_sha = _modules_sha256(self.model, self._frozen_modules)
        if after_frozen_sha != self.initial_frozen_sha256:
            raise RuntimeError("frozen backbone/policy_head changed during synthetic update!")

        tel_out_w_norm = float(self.model.telemetry_encoder[-1].weight.detach().norm().item())

        self.base_trainer.policy_version += 1
        self.base_trainer.rollouts_processed += 1
        self.base_trainer.transitions_processed += size
        self.base_trainer.optimizer_steps += len(metrics_rows)

        ret_var = float(returns.var(unbiased=False).item())
        ev = 1.0 - float((returns - batch["values"]).var(unbiased=False).item()) / ret_var if ret_var > 1e-9 else 0.0

        def avg(key: str) -> float:
            return sum(r[key] for r in metrics_rows) / max(1, len(metrics_rows))

        return {
            "policy_version": self.base_trainer.policy_version,
            "steps": size,
            "epochs_completed": epochs_completed,
            "exact_kl": final_exact_kl,
            "anchor_kl_vs_base": full_anchor_kl,
            "telemetry_out_weight_norm": tel_out_w_norm,
            "early_stop_kl": early_stop_kl,
            "loss": avg("loss"),
            "policy_loss": avg("policy_loss"),
            "value_loss": avg("value_loss"),
            "entropy": avg("entropy"),
            "clip_fraction": avg("clip_fraction"),
            "grad_norm": avg("grad_norm"),
            "explained_variance": ev,
            "visual_cnn_frozen_verified": True,
            "policy_head_frozen_verified": bool(cfg.freeze_policy_head),
        }

    def run_one_update(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        batch, episodes = self.collect_rollout(self.config.steps_per_update)
        ppo_stats = self.ppo_update_decision_only(batch)
        elapsed = time.perf_counter() - t0

        dists = [e["max_distance_m"] for e in episodes] if episodes else [0.0]
        rets = [e["episode_return"] for e in episodes] if episodes else [0.0]
        flips = sum(1 for e in episodes if e["termination_cause"] == "flip")
        fuel_outs = sum(1 for e in episodes if e["termination_cause"] == "fuel_out")
        td_ev = sum(e["air_touchdown_events"] for e in episodes)
        td_pen = sum(e["air_touchdown_penalties"] for e in episodes)
        wl_pen_sum = sum(float(e.get("wheel_lift_throttle_penalty_sum", 0.0)) for e in episodes)
        wl_steps = sum(int(e.get("wheel_lift_throttle_steps", 0)) for e in episodes)
        lsb_steps = sum(int(e.get("low_speed_brake_steps", 0)) for e in episodes)
        stag_steps = sum(int(e.get("stagnation_steps", 0)) for e in episodes)
        ep_steps = max(1, sum(int(e.get("steps", 0)) for e in episodes))
        ac = [sum(e["action_counts"][i] for e in episodes) for i in range(3)]
        ac_tot = max(1, sum(ac))

        summary = {
            "update_index": len(self.history) + 1,
            "elapsed_s": round(elapsed, 3),
            "steps_per_sec": round(ppo_stats["steps"] / max(1e-4, elapsed), 1),
            "episodes": len(episodes),
            "median_distance_m": round(statistics.median(dists), 2),
            "mean_distance_m": round(statistics.mean(dists), 2),
            "max_distance_m": round(max(dists), 2),
            "mean_return": round(statistics.mean(rets), 2),
            "flip_count": flips,
            "fuel_out_count": fuel_outs,
            "flip_rate": round(flips / max(1, len(episodes)), 3),
            "touchdowns": td_ev,
            "touchdown_penalties": td_pen,
            "bad_landing_ratio": round(td_pen / max(1, td_ev), 3),
            "wheel_lift_penalty_mean": round(wl_pen_sum / ep_steps, 6),
            "wheel_lift_nonzero_frac": round(wl_steps / ep_steps, 4),
            "low_speed_brake_frac": round(lsb_steps / ep_steps, 4),
            "stagnation_frac": round(stag_steps / ep_steps, 4),
            "action_fracs": [round(c / ac_tot, 3) for c in ac],
            **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in ppo_stats.items()},
        }
        self.history.append(summary)
        return summary

    def save_live_compatible_checkpoint(self, path: str | Path) -> Path:
        """Save a live_cli-compatible checkpoint preserving all 54 Adam second moments (P0-2 fix)."""
        if _modules_sha256(self.model, self._frozen_modules) != self.initial_frozen_sha256:
            raise RuntimeError("frozen backbone/policy_head integrity check failed before save")

        self.model.set_visual_backbone_frozen(False, freeze_policy_head=False)
        rebuilt = torch.optim.Adam(
            self.model.parameters(),
            lr=self.base_trainer.config.learning_rate,
            eps=1e-5,
        )
        if self._base_adam_state:
            dec_state = self.decision_optimizer.state
            for name, param in self.model.named_parameters():
                is_trained = any(name.startswith(f"{m}.") for m in self._trainable_modules)
                if is_trained and param in dec_state and "exp_avg_sq" in dec_state[param]:
                    src = dec_state[param]
                    rebuilt.state[param] = {
                        "step": src["step"].detach().clone(),
                        "exp_avg": torch.zeros_like(param),
                        "exp_avg_sq": src["exp_avg_sq"].detach().clone().to(param.device),
                    }
                elif name in self._base_adam_state:
                    src = self._base_adam_state[name]
                    rebuilt.state[param] = {
                        "step": src["step"].detach().clone(),
                        "exp_avg": torch.zeros_like(param),
                        "exp_avg_sq": src["exp_avg_sq"].detach().clone().to(param.device),
                    }
        self.base_trainer.optimizer = rebuilt
        saved = self.base_trainer.save_checkpoint(path)
        self.model.set_visual_backbone_frozen(True, freeze_policy_head=self.config.freeze_policy_head)
        return saved

    def train(
        self,
        *,
        on_update: Callable[[dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        base_group_lrs = [float(pg["lr"]) for pg in self.decision_optimizer.param_groups]
        total_updates = max(1, int(self.config.updates))
        for upd_idx in range(total_updates):
            if should_stop is not None and should_stop():
                break
            # Cosine LR decay (1.0 -> 0.15) so final updates integrate smoothly
            # across all curriculum modes without single-episode tail oscillation.
            if total_updates > 1:
                frac = upd_idx / float(total_updates - 1)
                lr_scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac))
                for pg, base_lr in zip(self.decision_optimizer.param_groups, base_group_lrs):
                    pg["lr"] = base_lr * lr_scale
            row = self.run_one_update()
            if on_update is not None:
                on_update(row)
        ckpt_name = f"checkpoint-policy-{self.base_trainer.policy_version}.pt"
        ckpt_path = self.save_live_compatible_checkpoint(out_dir / ckpt_name)
        report = {
            "config": asdict(self.config),
            "param_counts": self.param_counts,
            "visual_bank_info": self.visual_bank_info,
            "initial_action_prior": self.initial_action_prior,
            "visual_backbone_sha256": self.initial_visual_sha256,
            "frozen_modules": list(self._frozen_modules),
            "trainable_modules": list(self._trainable_modules),
            "final_checkpoint": str(ckpt_path),
            "updates_completed": len(self.history),
            "history": self.history,
        }
        (out_dir / "synthetic_train_report.json").write_text(json.dumps(report, indent=2))
        return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Repaired frozen-CNN + frozen-policy-head synthetic RL trainer")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT_PATH))
    parser.add_argument("--output-dir", default="artifacts/hcr-sim-repaired-001")
    parser.add_argument("--physics-config", default=None)
    parser.add_argument("--reward-config", default=None)
    parser.add_argument("--real-frames-dir", default=str(DEFAULT_REAL_FRAMES_DIR))
    parser.add_argument("--real-events-path", default=str(DEFAULT_REAL_EVENTS_PATH))
    parser.add_argument("--engine", default="box2d", choices=("box2d", "spring"))
    parser.add_argument("--mode", default="real_700_840_curriculum", choices=CURRICULUM_MODES)
    parser.add_argument("--updates", type=int, default=180)
    parser.add_argument("--steps-per-update", type=int, default=2048)
    parser.add_argument("--difficulty", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--gamma", type=float, default=0.992)
    parser.add_argument("--entropy-coef", type=float, default=0.015)
    parser.add_argument("--beta-anchor-kl", type=float, default=0.08)
    parser.add_argument("--beta-tel-l2", type=float, default=1.0e-3)
    parser.add_argument("--max-tel-norm", type=float, default=3.0)
    parser.add_argument("--visual-prior-scale", type=float, default=0.35)
    parser.add_argument("--visual-bank-sample-blend", type=float, default=0.0)
    parser.add_argument("--max-real-bank-frames", type=int, default=120)
    parser.add_argument("--policy-head-lr-scale", type=float, default=0.1)
    parser.add_argument("--monotone-odometer", action="store_true")
    parser.add_argument("--grounded-low-speed-brake-cost", type=float, default=0.0)
    parser.add_argument("--low-progress-stall-cost", type=float, default=0.0)
    parser.add_argument("--unfreeze-policy-head", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cfg = SyntheticTrainConfig(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        physics_config_path=args.physics_config,
        reward_config_path=args.reward_config,
        real_frames_dir=args.real_frames_dir,
        real_events_path=args.real_events_path,
        engine=args.engine,
        mode=args.mode,
        updates=args.updates,
        steps_per_update=args.steps_per_update,
        difficulty_scale=args.difficulty,
        learning_rate=args.lr,
        gamma=args.gamma,
        entropy_coef=args.entropy_coef,
        beta_anchor_kl=args.beta_anchor_kl,
        beta_tel_l2=args.beta_tel_l2,
        max_telemetry_norm=args.max_tel_norm,
        visual_prior_scale=args.visual_prior_scale,
        visual_bank_sample_blend=args.visual_bank_sample_blend,
        max_real_bank_frames=args.max_real_bank_frames,
        policy_head_lr_scale=args.policy_head_lr_scale,
        monotone_odometer=args.monotone_odometer,
        grounded_low_speed_brake_cost_per_second=args.grounded_low_speed_brake_cost,
        low_progress_stall_cost_per_second=args.low_progress_stall_cost,
        freeze_policy_head=not args.unfreeze_policy_head,
        seed=args.seed,
    )
    trainer = FrozenVisualSyntheticTrainer(cfg)
    print(
        f"Loaded {cfg.checkpoint_path} | frozen={trainer.param_counts['frozen_parameters']:,} "
        f"trainable={trainer.param_counts['trainable_parameters']:,} "
        f"(freeze_policy_head={cfg.freeze_policy_head}, ph_lr_scale={cfg.policy_head_lr_scale}) "
        f"visual_bank={trainer.visual_bank_info['frame_count']} frames "
        f"(scale={cfg.visual_prior_scale}, blend={cfg.visual_bank_sample_blend}) "
        f"real_anchor_rows={0 if trainer.real_anchor_tel is None else trainer.real_anchor_tel.shape[0]} "
        f"init_prior={trainer.initial_action_prior}",
        flush=True,
    )

    def log_row(row: dict[str, Any]) -> None:
        if row["update_index"] == 1 or row["update_index"] % 20 == 0 or row["update_index"] == cfg.updates:
            print(
                f"[upd {row['update_index']:03d} v{row['policy_version']}] "
                f"med={row['median_distance_m']:6.1f}m max={row['max_distance_m']:6.1f}m "
                f"ret={row['mean_return']:6.2f} flip={row['flip_rate']*100:4.0f}% "
                f"wl={row['wheel_lift_nonzero_frac']*100:4.1f}% "
                f"lsb={row['low_speed_brake_frac']*100:4.1f}% stag={row['stagnation_frac']*100:4.1f}% "
                f"kl={row['exact_kl']:.4f} akl={row['anchor_kl_vs_base']:.4f} "
                f"twn={row['telemetry_out_weight_norm']:.2f} ({row['steps_per_sec']:.0f} step/s)",
                flush=True,
            )

    report = trainer.train(on_update=log_row)
    print(f"Saved live-compatible checkpoint: {report['final_checkpoint']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
