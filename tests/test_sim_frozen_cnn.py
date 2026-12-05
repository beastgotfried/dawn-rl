"""Tests for the synthetic HCR1 physics simulator and frozen-CNN decision PPO trainer."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from dawn_rl.hud_policy import (
    DECISION_MODULES,
    HudImpalaActorCritic,
    HudPolicyConfig,
    SYNTHETIC_DECISION_MODULES,
    VISUAL_BACKBONE_MODULES,
)
from dawn_rl.ppo import PPOConfig, PPOTrainer
from dawn_rl.sim.env import SyntheticHcrEnv
from dawn_rl.sim.physics import HcrPhysicsConfig, HcrVehicleSim, load_physics_config
from dawn_rl.sim.terrain import CURRICULUM_MODES, generate_terrain
from dawn_rl.sim.trainer import (
    FrozenVisualSyntheticTrainer,
    SyntheticTrainConfig,
    _modules_sha256,
    _visual_backbone_sha256,
)


def test_all_terrain_modes_valid():
    for mode in CURRICULUM_MODES:
        seg = generate_terrain(mode=mode, seed=123, length_m=600.0)
        assert len(seg.heights) > 100
        assert len(seg.fuel_cans) >= 2
        if seg.mode != "steep_bowl_escape":
            assert abs(seg.height(0.0)) < 1e-6
        slope = seg.slope_fit_deg(40.0, 44.0)
        assert -70.0 <= slope <= 70.0


@pytest.mark.parametrize("engine", ["box2d", "spring"])
def test_vehicle_physics_and_env_step_contract(engine: str):
    cfg = load_physics_config()
    env = SyntheticHcrEnv(physics_config=cfg, engine=engine, mode="hard_hills_500m", domain_randomization=False, seed=7)
    tel, info = env.reset(seed=7)
    assert tel.shape == (24,)
    assert tel.dtype == np.float32
    assert bool(np.isfinite(tel).all())

    max_dist = 0.0
    for step in range(80):
        action = 1 if step % 4 != 3 else 0
        tel, reward, terminated, truncated, step_info = env.step(action)
        assert tel.shape == (24,)
        assert bool(np.isfinite(tel).all())
        assert np.isfinite(reward)
        max_dist = max(max_dist, step_info["distance_m"])
        if terminated or truncated:
            break
    assert max_dist > 15.0


def test_frozen_visual_cnn_bit_for_bit_preserved(tmp_path: Path):
    model = HudImpalaActorCritic(HudPolicyConfig(telemetry_dim=24, telemetry_hidden_dim=64))
    base_trainer = PPOTrainer(model, config=PPOConfig(learning_rate=2e-4), device="cpu", seed=11)
    start_ckpt = tmp_path / "start-policy.pt"
    base_trainer.save_checkpoint(start_ckpt)
    initial_sha = _visual_backbone_sha256(model)
    initial_frozen_sha = _modules_sha256(model, VISUAL_BACKBONE_MODULES + ("policy_head",))

    train_cfg = SyntheticTrainConfig(
        checkpoint_path=str(start_ckpt),
        output_dir=str(tmp_path / "out"),
        mode="real_700_840_curriculum",
        updates=2,
        steps_per_update=256,
        epochs=2,
        minibatch_size=64,
        freeze_policy_head=True,
        real_frames_dir=str(tmp_path / "nonexistent_frames"),
        real_events_path=str(tmp_path / "nonexistent_events.jsonl"),
        device="cpu",
        seed=11,
    )
    syn = FrozenVisualSyntheticTrainer(train_cfg)
    assert syn.param_counts["frozen_parameters"] == 1_626_227
    assert syn.param_counts["trainable_parameters"] == 10_049

    # Capture initial trainable weights to prove they actually move
    before_dec = {
        k: v.detach().clone()
        for k, v in syn.model.state_dict().items()
        if any(k.startswith(f"{m}.") for m in SYNTHETIC_DECISION_MODULES)
    }
    report = syn.train()
    assert report["updates_completed"] == 2
    assert _visual_backbone_sha256(syn.model) == initial_sha
    assert _modules_sha256(syn.model, VISUAL_BACKBONE_MODULES + ("policy_head",)) == initial_frozen_sha

    changed_dec = any(
        not torch.equal(before_dec[k], syn.model.state_dict()[k])
        for k in before_dec
    )
    assert changed_dec, "trainable decision parameters should update during PPO"

    # Reload saved checkpoint with standard live PPOTrainer to guarantee live_cli compatibility
    reloaded = PPOTrainer.load_checkpoint(report["final_checkpoint"], device="cpu")
    assert reloaded.policy_version == 2
    assert _visual_backbone_sha256(reloaded.model) == initial_sha
    assert _modules_sha256(reloaded.model, VISUAL_BACKBONE_MODULES + ("policy_head",)) == initial_frozen_sha
    assert reloaded.model.config.telemetry_dim == 24
