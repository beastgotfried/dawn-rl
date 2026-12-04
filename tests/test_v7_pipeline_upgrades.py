"""Tests for HCR v7 pipeline upgrades: telemetry residual, epoch-exact KL, and soft batch completion."""
from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
from dawn_rl.live_cli import check_configuration, read_configuration, _configure_resumed_ppo
from dawn_rl.live_training import (
    BatchCollectionConfig,
    CollectorConfig,
    TrainingLimits,
    _audit_visual_reward,
    collect_rollout,
    collect_training_batch,
    run_training,
)
from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper
from dawn_rl.network_telemetry import NetworkRecorder
from dawn_rl.ppo import PPOConfig, PPOTrainer, RolloutBatch
from dawn_rl.telemetry import DrivingTelemetryTracker, TELEMETRY_DIM


def _small_config(*, telemetry_dim: int = 0) -> HudPolicyConfig:
    return HudPolicyConfig(
        image_height=16, image_width=32, depths=(4, 8, 8),
        embedding_dim=16, hidden_dim=16,
        fuel_height=8, fuel_width=16, rpm_height=12, rpm_width=16,
        hud_embedding_dim=8, telemetry_dim=telemetry_dim, telemetry_hidden_dim=16,
    )


def _sample_obs(cfg: HudPolicyConfig, batch: int = 2) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {
        "screen": torch.randint(0, 256, (batch, *cfg.observation_shapes["screen"]), dtype=torch.uint8),
        "fuel": torch.randint(0, 256, (batch, *cfg.observation_shapes["fuel"]), dtype=torch.uint8),
        "rpm": torch.randint(0, 256, (batch, *cfg.observation_shapes["rpm"]), dtype=torch.uint8),
    }
    if cfg.telemetry_dim > 0:
        out["telemetry"] = torch.randn((batch, cfg.telemetry_dim), dtype=torch.float32)
    return out


class _FakeEnv:
    def __init__(self, cfg: HudPolicyConfig, episode_lengths: list[int]):
        self.cfg = cfg
        self.lengths = list(episode_lengths)
        self.ep_idx = 0
        self.step_idx = 0
        self.t = 10.0
        self.dist = 0.0
        self.halted = 0

    def _obs(self):
        return {
            "screen": np.zeros(self.cfg.observation_shapes["screen"], dtype=np.uint8),
            "fuel": np.zeros(self.cfg.observation_shapes["fuel"], dtype=np.uint8),
            "rpm": np.zeros(self.cfg.observation_shapes["rpm"], dtype=np.uint8),
        }

    def reset(self):
        self.step_idx = 0
        self.dist = 0.0
        self.t += 1.0
        return self._obs(), {
            "distance_m": 0.0, "body_angle_deg": 5.0, "fuel_fraction": 1.0,
            "observation_captured_at": self.t, "max_frame_age_seconds": 1000.0,
            "history_valid_frames": 4, "stream_epoch": 1, "source_sequence_id": 1,
        }

    def step(self, action):
        self.step_idx += 1
        self.t += 0.1
        self.dist += 1.0 if int(action) == 1 else 0.0
        target_len = self.lengths[min(self.ep_idx, len(self.lengths) - 1)]
        done = self.step_idx >= target_len
        if done:
            self.ep_idx += 1
        return self._obs(), 0.1, done, False, {
            "executed_action": int(action), "action_accepted": True,
            "distance_m": self.dist, "body_angle_deg": 10.0 + self.step_idx,
            "fuel_fraction": max(0.0, 1.0 - 0.01 * self.step_idx),
            "observation_captured_at": self.t, "max_frame_age_seconds": 1000.0,
            "history_valid_frames": 4, "stream_epoch": 1,
            "source_sequence_id": 1 + self.step_idx,
            "action_source_sequence_id": self.step_idx,
        }

    def halt(self):
        self.halted += 1

    def close(self):
        pass


def test_telemetry_tracker_causal_dynamics_and_wraparound():
    tracker = DrivingTelemetryTracker()
    v0 = tracker.reset({"distance_m": 0.0, "body_angle_deg": 175.0, "fuel_fraction": 0.9,
                        "observation_captured_at": 10.0})
    assert v0.shape == (TELEMETRY_DIM,) and v0.dtype == np.float32
    assert v0[4] == 1.0 and v0[6] == 1.0 and v0[9] == 1.0
    assert v0[10] == 0.0  # no_progress_seconds starts at 0

    # Cross +175 -> -175 deg in 0.1s => +10 deg / 0.1s = +100 deg/s => 100/180
    v1 = tracker.update(1, {"distance_m": 2.0, "body_angle_deg": -175.0, "fuel_fraction": 0.88,
                            "observation_captured_at": 10.1})
    assert math.isclose(float(v1[2]), 100.0 / 180.0, rel_tol=1e-4)
    assert math.isclose(float(v1[7]), 20.0 / 20.0, rel_tol=1e-4)  # 2m / 0.1s = 20 m/s
    assert v1[12] == 1.0 and v1[14] == 1.0  # prev_action=accelerate, recent_accel_frac=1

    # Missing OCR and unchanged max distance increments no_progress timer without inventing speed.
    v2 = tracker.update(2, {"distance_m": None, "reward_deferred": True, "body_angle_deg": None,
                            "fuel_fraction": None, "observation_captured_at": 11.1})
    assert v2[4] == 0.0 and v2[6] == 0.0 and v2[9] == 0.0
    assert v2[2] == 0.0 and v2[7] == 0.0
    assert math.isclose(float(v2[10]), 1.0 / 5.0, rel_tol=1e-4)
    assert v2[13] == 1.0 and math.isclose(float(v2[15]), 0.5, rel_tol=1e-4)


def test_telemetry_upgrade_preserves_exact_step0_predictions_and_roundtrips(tmp_path):
    base_cfg = _small_config(telemetry_dim=0)
    base_model = HudImpalaActorCritic(base_cfg)
    base_trainer = PPOTrainer(base_model, PPOConfig(epochs=1, minibatch_size=4, target_kl=None))
    # Run one update so Adam state is populated on all 50 visual tensors.
    obs = _sample_obs(base_cfg, batch=8)
    with torch.inference_mode():
        actions, log_probs, _, values = base_model.get_action_and_value(obs)
    batch = RolloutBatch(
        observations=obs, actions=actions, rewards=torch.ones(8), values=values,
        old_log_probs=log_probs, next_values=torch.zeros(8),
        terminated=torch.tensor([False] * 7 + [True]), truncated=torch.zeros(8, dtype=torch.bool),
        policy_version=0,
    )
    base_trainer.update(batch)
    ckpt = base_trainer.save_checkpoint(tmp_path / "base.pt")

    upgraded = PPOTrainer.upgrade_checkpoint_for_telemetry(ckpt, telemetry_dim=TELEMETRY_DIM, telemetry_hidden_dim=16)
    assert upgraded.policy_version == base_trainer.policy_version
    assert upgraded.optimizer_steps == base_trainer.optimizer_steps

    # Step-0 predictions must be BIT-EXACT regardless of telemetry values.
    up_obs = {**obs, "telemetry": torch.randn((8, TELEMETRY_DIM), dtype=torch.float32) * 5.0}
    with torch.inference_mode():
        base_logits, base_values = base_trainer.model(obs)
        up_logits, up_values = upgraded.model(up_obs)
    assert torch.equal(base_logits, up_logits)
    assert torch.equal(base_values, up_values)

    # Initial upgraded checkpoint must pass strict save/load Adam validation before step 1.
    up_ckpt = upgraded.save_checkpoint(tmp_path / "upgraded_initial.pt")
    reloaded = PPOTrainer.load_checkpoint(up_ckpt)
    assert reloaded.model.config.telemetry_dim == TELEMETRY_DIM

    # Verify NetworkRecorder also accepts telemetry-enabled models cleanly.
    recorder = NetworkRecorder(reloaded.model, tmp_path / "dash", min_interval_seconds=0)
    recorder.capture({k: v[:1] for k, v in up_obs.items()}, mode="offline")


def test_epoch_exact_kl_guarantees_full_epoch_coverage():
    cfg = _small_config(telemetry_dim=TELEMETRY_DIM)
    model = HudImpalaActorCritic(cfg)
    trainer = PPOTrainer(
        model,
        PPOConfig(learning_rate=1e-4, epochs=4, minibatch_size=16, target_kl=0.025, kl_stop_mode="epoch_exact"),
    )
    obs = _sample_obs(cfg, batch=64)
    with torch.inference_mode():
        actions, log_probs, _, values = model.get_action_and_value(obs)
    batch = RolloutBatch(
        observations=obs, actions=actions, rewards=torch.randn(64), values=values,
        old_log_probs=log_probs, next_values=values,
        terminated=torch.tensor([False] * 63 + [True]), truncated=torch.zeros(64, dtype=torch.bool),
        policy_version=0,
    )
    res = trainer.update(batch)
    assert res["kl_stop_mode"] == "epoch_exact"
    assert res["epochs_completed"] >= 1
    assert res["unique_row_coverage"] == 1.0
    assert res["unoptimized_rows"] == 0
    assert len(res["epoch_exact_kls"]) == res["epochs_completed"]


def test_soft_batch_completion_finishes_active_episode_without_truncation():
    cfg = _small_config(telemetry_dim=TELEMETRY_DIM)
    trainer = PPOTrainer(HudImpalaActorCritic(cfg), PPOConfig(minibatch_size=8, target_kl=None))
    # Two episodes: 12 steps + 14 steps = 26 steps. target_steps=20, finish_max=32 ->
    # second episode should finish naturally at 14 steps (total 26), 0 truncations!
    env = _FakeEnv(cfg, [12, 14])
    batch_cfg = BatchCollectionConfig(
        target_steps=20, max_episodes=4, max_seconds=60.0,
        max_observation_bytes=64 * 1024 * 1024, finish_active_episode_max_steps=32,
    )
    collected = collect_training_batch(
        trainer, env, batch_cfg, collector_config=CollectorConfig(32, 60.0),
        clock=lambda: env.t,
    )
    assert collected.batch.size == 26
    assert collected.metrics["terminal_episodes"] == 2
    assert collected.metrics["truncated_episodes"] == 0
    assert collected.metrics["batch_target_reached"] is True
    assert "telemetry" in collected.batch.observations
    assert collected.batch.observations["telemetry"].shape == (26, TELEMETRY_DIM)


def test_v7_config_validates_and_ppo_hparams_override_works():
    v7_path = Path("configs/hcr-live-10hz-visual-v7.json")
    payload = read_configuration(v7_path)
    report = check_configuration(payload)
    assert report["configuration_complete"] is True
    assert payload["model"]["telemetry_dim"] == TELEMETRY_DIM
    assert payload["ppo"]["kl_stop_mode"] == "epoch_exact"
    assert payload["ppo"]["minibatch_size"] == 256
    assert payload["visual_reward"]["topple_eligibility_version"] == 2

    trainer = PPOTrainer(HudImpalaActorCritic(_small_config()), PPOConfig(learning_rate=2.5e-4, minibatch_size=32))
    target_ppo = PPOConfig(**payload["ppo"])
    with pytest.raises(ValueError, match="override-ppo-hparams"):
        _configure_resumed_ppo(trainer, target_ppo, override_discounts=True, override_learning_rate=True)
    info = _configure_resumed_ppo(trainer, target_ppo, override_ppo_hparams=True)
    assert info["ppo_hparams_override_requested"] is True
    assert info["discount_override_requested"] is True
    assert trainer.config == target_ppo
    assert trainer.optimizer.param_groups[0]["lr"] == target_ppo.learning_rate


def test_v7_visual_reward_topple_above_legacy_caps_passes_collector_audit():
    payload = read_configuration(Path("configs/hcr-live-10hz-visual-v7.json"))
    cfg = VisualRewardConfig(**payload["visual_reward"])
    state = {"angle": 70.0}

    class _NoRefuels:
        def reset(self): pass
        def update(self, *a, **k): return None

    shaper = VisualRewardShaper(
        cfg,
        fuel_estimator=lambda *a, **k: {"accepted": True, "fill_fraction": 0.6},
        pose_estimator=lambda *a, **k: {"pose_accepted": True, "body_angle_deg": state["angle"]},
        refuel_tracker=_NoRefuels(),
    )
    angles = [70.0, 82.0, 96.0, 115.0, 135.0, 155.0, 170.0, -175.0, -170.0,
              -170.0, -170.0, -170.0, -170.0, -170.0, -170.0, -170.0]
    total_paid = 0.0
    for i, ang in enumerate(angles):
        state["angle"] = ang
        deferred = (i == 7)
        reward = shaper.observe(
            object(), state="gameplay", timestamp=1.0 + i * 0.1, sequence_id=10 + i,
            episode_id=0, stream_epoch=1, generation=1, invalidations=0,
            distance_m=None if deferred else 518.0, progress_deferred=deferred, state_confident=True,
        )
        info = dict(
            shaper.last_info, game_state="gameplay", terminated=False,
            distance_m=None if deferred else 518.0, reward_deferred=deferred,
            reward_deferred_seconds=0.1 if deferred else 0.0,
            source_sequence_id=10 + i, stream_epoch=1, observation_generation=1,
            history_invalidations=0, observation_captured_at=1.0 + i * 0.1,
            reward_progress=0.0, reward_terminal=0.0,
        )
        audit = {}
        _audit_visual_reward(audit, info, reward, expected_config=cfg)
        total_paid += -audit["reward_topple_risk"]
    assert total_paid > 0.7  # exceeds legacy 0.5 incident cap cleanly


def test_run_training_clamps_soft_batch_cap_to_max_transitions(tmp_path):
    cfg = _small_config(telemetry_dim=TELEMETRY_DIM)
    trainer = PPOTrainer(HudImpalaActorCritic(cfg), PPOConfig(minibatch_size=8, target_kl=None))
    env = _FakeEnv(cfg, [10, 20])
    batch_cfg = BatchCollectionConfig(
        target_steps=16, finish_active_episode_max_steps=32,
        max_episodes=4, max_seconds=60.0, max_observation_bytes=64 * 1024 * 1024,
    )
    status = run_training(
        trainer, env, tmp_path / "run",
        limits=TrainingLimits(max_updates=2, max_transitions=22, max_seconds=60.0),
        collector_config=CollectorConfig(32, 60.0),
        batch_config=batch_cfg,
        clock=lambda: env.t,
    )
    assert status["status"] == "completed"
    assert status["transitions_collected"] <= 22
