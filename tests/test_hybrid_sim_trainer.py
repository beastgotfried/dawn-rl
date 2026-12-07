"""Unit tests for the calibrated Blue Garage Car physics config and Hybrid sim trainer."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig, VISUAL_BACKBONE_MODULES
from dawn_rl.ppo import PPOConfig, PPOTrainer
from dawn_rl.sim.box2d_physics import Box2DHcrVehicleSim
from dawn_rl.sim.env import SyntheticHcrEnv
from dawn_rl.sim.physics import load_physics_config
from dawn_rl.sim.terrain import TerrainSegment
from dawn_rl.sim.trainer import (
    FrozenVisualSyntheticTrainer,
    SyntheticTrainConfig,
    _modules_sha256,
    load_real_telemetry_anchor_buffer,
)
from dawn_rl.telemetry import TELEMETRY_V9_DIM


BLUE_PHYSICS_PATH = Path("configs/sim/hcr1-garage-blue-physics.json")
BLUE_REWARD_PATH = Path("configs/hcr-live-20hz-visual-v9-garage-blue-scratch.json")


def _flat_terrain() -> TerrainSegment:
    return TerrainSegment(
        mode="flat",
        seed=0,
        dx=0.5,
        x_min=-20.0,
        heights=[0.0 for _ in range(640)],
        fuel_cans=[{"x": 90.0, "y": 0.8}, {"x": 180.0, "y": 0.8}],
    )


def _step_control(sim: Box2DHcrVehicleSim, action: int):
    substeps = max(1, int(round(sim.config.physics_hz / sim.config.control_hz)))
    dt = 1.0 / sim.config.physics_hz
    for _ in range(substeps):
        sim.step_physics(action, dt)
        if sim.state.terminated:
            break
    return sim.state


def test_blue_physics_config_matches_calibrated_mechanics() -> None:
    cfg = load_physics_config(BLUE_PHYSICS_PATH)
    assert cfg.control_hz == 20.0
    assert cfg.com_x_offset_m < -0.2
    assert 0.015 <= cfg.fuel_burn_per_second <= 0.045
    assert cfg.air_brake_pitch_torque > cfg.air_accel_pitch_torque

    # Full-GAS flat launch lifts front wheel and flips without throttle release
    sim = Box2DHcrVehicleSim(_flat_terrain(), cfg)
    sim.reset()
    lifted = False
    flipped = False
    max_ang = 0.0
    for _ in range(90):  # 4.5s at 20Hz
        s = _step_control(sim, 1)
        max_ang = max(max_ang, abs(math.degrees(s.theta)))
        if s.front_clearance_radii > 1.15:
            lifted = True
        if s.terminated and s.termination_cause == "flip":
            flipped = True
            break
    assert lifted
    assert flipped or max_ang >= 95.0

    # Flat COAST recovery: 70 deg recovers, 101 deg flips
    sim_ok = Box2DHcrVehicleSim(_flat_terrain(), cfg)
    sim_ok.reset()
    sim_ok.chassis.angle = math.radians(70.0)
    for _ in range(50):
        _step_control(sim_ok, 0)
    assert not sim_ok.state.terminated

    sim_ponr = Box2DHcrVehicleSim(_flat_terrain(), cfg)
    sim_ponr.reset()
    sim_ponr.chassis.angle = math.radians(101.0)
    for _ in range(50):
        s = _step_control(sim_ponr, 0)
        if s.terminated:
            break
    assert sim_ponr.state.terminated and sim_ponr.state.termination_cause == "flip"


def test_synthetic_env_v9_tracks_wheel_lift_gate() -> None:
    cfg = load_physics_config(BLUE_PHYSICS_PATH)
    env = SyntheticHcrEnv(
        physics_config=cfg,
        reward_config_path=BLUE_REWARD_PATH,
        telemetry_dim=TELEMETRY_V9_DIM,
        engine="box2d",
        mode="garage_blue_all_envs",
        max_episode_seconds=10.0,
        domain_randomization=False,
        action_delay=False,
        telemetry_noise=False,
        seed=7,
    )
    tel, _ = env.reset()
    assert tel.shape == (TELEMETRY_V9_DIM,)
    assert np.all(np.isfinite(tel))

    saw_wheel_lift_penalty = False
    for _ in range(80):
        tel, rew, term, trunc, info = env.step(1)  # pure GAS triggers wheel-lift gate
        assert tel.shape == (TELEMETRY_V9_DIM,)
        assert np.isfinite(rew)
        if float(info.get("wheel_lift_throttle_penalty") or 0.0) > 0.0:
            saw_wheel_lift_penalty = True
        if term or trunc:
            summary = info["episode_summary"]
            assert "wheel_lift_throttle_penalty_sum" in summary
            assert "wheel_lift_throttle_steps" in summary
            break
    assert saw_wheel_lift_penalty


def _make_dummy_checkpoint(path: Path) -> Path:
    model = HudImpalaActorCritic(HudPolicyConfig(telemetry_dim=TELEMETRY_V9_DIM, telemetry_hidden_dim=64))
    trainer = PPOTrainer(model=model, config=PPOConfig(learning_rate=2.5e-4), device="cpu")
    # Run one tiny dummy step so all 54 Adam moments are populated
    obs = {
        "screen": torch.randint(0, 255, (2, 12, 72, 160), dtype=torch.uint8),
        "fuel": torch.randint(0, 255, (2, 3, 16, 96), dtype=torch.uint8),
        "rpm": torch.randint(0, 255, (2, 3, 48, 64), dtype=torch.uint8),
        "telemetry": torch.zeros((2, TELEMETRY_V9_DIM), dtype=torch.float32),
    }
    logits, values = model(obs)
    loss = logits.square().mean() + values.square().mean()
    trainer.optimizer.zero_grad()
    loss.backward()
    trainer.optimizer.step()
    trainer.policy_version = 30
    return trainer.save_checkpoint(path)


def _make_dummy_frames_and_events(tmp_path: Path) -> tuple[Path, Path, Path]:
    frames_dir = tmp_path / "frames" / "clip_a"
    frames_dir.mkdir(parents=True)
    rng = np.random.default_rng(123)
    for i in range(1, 9):
        arr = rng.integers(0, 255, size=(108, 240, 3), dtype=np.uint8)
        Image.fromarray(arr).save(frames_dir / f"frame-{i:04d}.png")

    ev1 = tmp_path / "events1.jsonl"
    ev2 = tmp_path / "events2.jsonl"
    for ev_path, offset in ((ev1, 0.0), (ev2, 10.0)):
        lines = []
        for idx in range(12):
            lines.append(json.dumps({
                "event": "transition",
                "episode_transition_index": idx,
                "action": idx % 3,
                "distance_m": offset + float(idx),
                "fuel_fraction": max(0.1, 1.0 - 0.02 * idx),
                "body_angle_deg": float(idx * 2.0),
                "ground_valid": True,
                "airborne": False,
                "single_wheel_contact": idx % 4 == 0,
                "min_wheel_clearance_radii": 0.1,
                "front_clearance_radii": 0.4 if idx % 4 == 0 else 0.1,
                "rear_clearance_radii": 0.1,
                "terrain_slope_under_deg": 3.0,
                "terrain_slope_ahead_deg": 5.0,
                "pitch_vs_terrain_deg": float(idx * 2.0 - 3.0),
                "outcome_observation_captured_at": 100.0 + 0.05 * idx,
            }))
        ev_path.write_text("\n".join(lines) + "\n")
    return tmp_path / "frames", ev1, ev2


def test_hybrid_trainer_preserves_frozen_cnn_and_all_adam_moments(tmp_path: Path) -> None:
    ckpt_path = _make_dummy_checkpoint(tmp_path / "base-v30.pt")
    frames_dir, ev1, ev2 = _make_dummy_frames_and_events(tmp_path)

    # Multi-path telemetry anchor buffer
    buf = load_real_telemetry_anchor_buffer(f"{ev1},{ev2}", max_rows=100, telemetry_dim=TELEMETRY_V9_DIM)
    assert buf is not None and buf.shape == (24, TELEMETRY_V9_DIM)

    # Hybrid mode (frozen CNN + frozen policy_head + real manifold blend)
    out_dir = tmp_path / "hybrid-out"
    cfg = SyntheticTrainConfig(
        checkpoint_path=str(ckpt_path),
        output_dir=str(out_dir),
        physics_config_path=str(BLUE_PHYSICS_PATH),
        reward_config_path=str(BLUE_REWARD_PATH),
        real_frames_dir=str(frames_dir),
        real_events_path=f"{ev1},{ev2}",
        engine="box2d",
        mode="garage_blue_all_envs",
        updates=1,
        steps_per_update=64,
        minibatch_size=32,
        epochs=2,
        visual_prior_scale=1.0,
        visual_bank_sample_blend=0.5,
        max_telemetry_norm=12.0,
        freeze_policy_head=True,
        seed=11,
    )
    trainer = FrozenVisualSyntheticTrainer(cfg)
    before_visual_sha = _modules_sha256(trainer.model, VISUAL_BACKBONE_MODULES)
    assert trainer.visual_bank.shape[0] >= 2
    assert trainer.initial_action_prior["entropy"] > 0.0

    report = trainer.train()
    assert report["updates_completed"] == 1
    assert "wheel_lift_penalty_mean" in report["history"][0]
    assert _modules_sha256(trainer.model, VISUAL_BACKBONE_MODULES) == before_visual_sha

    reloaded = PPOTrainer.load_checkpoint(report["final_checkpoint"], device="cpu")
    assert reloaded.policy_version == 31
    assert _modules_sha256(reloaded.model, VISUAL_BACKBONE_MODULES) == before_visual_sha
    # All 54 Adam moments preserved for full live resume
    assert len(reloaded.optimizer.state) == len(list(reloaded.model.parameters()))
    for param in reloaded.model.parameters():
        assert "exp_avg_sq" in reloaded.optimizer.state[param]

    # Hybrid mode with differential policy_head LR when unfrozen
    cfg_unfrozen = SyntheticTrainConfig(
        checkpoint_path=str(ckpt_path),
        output_dir=str(tmp_path / "hybrid-unfrozen"),
        physics_config_path=str(BLUE_PHYSICS_PATH),
        reward_config_path=str(BLUE_REWARD_PATH),
        real_frames_dir=str(frames_dir),
        real_events_path=str(ev1),
        updates=1,
        steps_per_update=64,
        minibatch_size=32,
        epochs=1,
        visual_prior_scale=1.0,
        visual_bank_sample_blend=0.5,
        freeze_policy_head=False,
        policy_head_lr_scale=0.1,
        learning_rate=1.0e-4,
        seed=12,
    )
    trainer_u = FrozenVisualSyntheticTrainer(cfg_unfrozen)
    lrs = [group["lr"] for group in trainer_u.decision_optimizer.param_groups]
    assert len(lrs) == 2
    assert math.isclose(lrs[0], 1.0e-4)
    assert math.isclose(lrs[1], 1.0e-5)
    trainer_u.run_one_update()
    assert _modules_sha256(trainer_u.model, VISUAL_BACKBONE_MODULES) == before_visual_sha


def test_monotone_odometer_and_anti_stagnation_shaping() -> None:
    cfg = load_physics_config(BLUE_PHYSICS_PATH)
    env = SyntheticHcrEnv(
        physics_config=cfg,
        reward_config_path=BLUE_REWARD_PATH,
        telemetry_dim=TELEMETRY_V9_DIM,
        engine="box2d",
        mode="countryside_full",
        max_episode_seconds=10.0,
        domain_randomization=False,
        action_delay=False,
        telemetry_noise=False,
        monotone_odometer=True,
        grounded_low_speed_brake_cost_per_second=0.5,
        low_progress_stall_cost_per_second=0.3,
        low_progress_stall_grace_seconds=1.0,
        seed=5,
    )
    env.reset()
    # Drive forward briefly, then brake/reverse to test monotone odometer & penalties
    prev_d = 0.0
    for _ in range(15):
        _, _, term, trunc, info = env.step(1)
        assert info["distance_m"] >= prev_d - 1e-6
        prev_d = info["distance_m"]
        if term or trunc:
            break
    saw_lsb = False
    saw_stag = False
    for _ in range(50):
        _, _, term, trunc, info = env.step(2)
        assert info["distance_m"] >= prev_d - 1e-6
        assert info["reward_progress"] >= 0.0
        prev_d = info["distance_m"]
        if float(info.get("reward_low_speed_brake", 0.0)) < 0.0:
            saw_lsb = True
        if float(info.get("reward_low_progress_stall", 0.0)) < 0.0:
            saw_stag = True
        if term or trunc:
            break
    assert saw_lsb
    assert saw_stag


def test_loop_gate_catches_real_run048_hill_brake_regression() -> None:
    """Verify the executable pre-deployment gate catches Run 048 v150's uphill brake bias."""
    from dawn_rl.sim.loop import verify_sim_checkpoint_gates

    v150 = Path("artifacts/hcr-sim-048-garage-blue-hybrid-120u/checkpoint-policy-150.pt")
    v30 = Path("artifacts/hcr-20hz-047-garage-blue-wheelgate-t27/checkpoint-policy-30.pt")
    ev48 = Path("artifacts/hcr-20hz-048-garage-blue-postsim-hybrid/events.jsonl")
    bank_dir = Path("artifacts/hcr-sim-blue-visual-bank/frames")
    if not (v150.exists() and v30.exists() and ev48.exists() and bank_dir.exists()):
        return
    report = verify_sim_checkpoint_gates(
        v150, v30, BLUE_PHYSICS_PATH, BLUE_REWARD_PATH, bank_dir, [ev48], eval_episodes=4,
    )
    assert report["gates"]["planted_uphill_gas_gt_brake"]["passed"] is False
    assert report["gates"]["stagnation_gas_gt_brake"]["passed"] is False
    assert report["all_passed"] is False


def test_detached_value_blocks_value_gradient_leakage_into_telemetry() -> None:
    """Prove value_loss produces zero gradient on telemetry_encoder when detached."""
    model = HudImpalaActorCritic(HudPolicyConfig(telemetry_dim=TELEMETRY_V9_DIM, telemetry_hidden_dim=64))
    vf = torch.ones((4, model.config.hidden_dim), dtype=torch.float32)
    tel = torch.randn((4, TELEMETRY_V9_DIM), dtype=torch.float32)
    ret = torch.full((4,), -50.0, dtype=torch.float32)
    tel_out = model.telemetry_encoder(tel)
    features = vf + tel_out
    vals = model.value_head(features.detach()).squeeze(-1)
    vloss = 0.5 * (vals - ret).square().mean()
    model.zero_grad()
    vloss.backward()
    for p in model.telemetry_encoder.parameters():
        assert p.grad is None
    assert model.value_head.weight.grad is not None and float(model.value_head.weight.grad.norm()) > 0.0


def test_nosedive_non_gas_shaping_penalizes_coast_and_brake_not_gas() -> None:
    """Active recoverable nosedive charges COAST (1x) and BRAKE (2x), never GAS."""
    import math

    phys = load_physics_config(BLUE_PHYSICS_PATH)
    env = SyntheticHcrEnv(
        physics_config=phys,
        reward_config_path=BLUE_REWARD_PATH,
        telemetry_dim=TELEMETRY_V9_DIM,
        engine="box2d",
        mode="steep_crest_and_trough",
        domain_randomization=False,
        action_delay=False,
        telemetry_noise=False,
        nosedive_non_gas_cost_per_second=0.60,
        seed=7,
    )
    env.reset()
    # Place chassis airborne in an active -40 deg nosedive over flat ground
    def _set_nosedive() -> None:
        env.sim.chassis.position = (5.0, 12.0)
        env.sim.chassis.angle = math.radians(-40.0)
        env.sim.chassis.angularVelocity = -0.3
        env.sim.chassis.linearVelocity = (8.0, -1.0)
        env.sim.rear_wheel.position = (3.8, 12.6)
        env.sim.front_wheel.position = (6.0, 10.9)

    _set_nosedive()
    _, _, _, _, info_c = env.step(0)
    _set_nosedive()
    _, _, _, _, info_b = env.step(2)
    _set_nosedive()
    _, _, _, _, info_g = env.step(1)
    assert info_c["reward_nosedive_non_gas"] < 0.0
    assert info_b["reward_nosedive_non_gas"] < info_c["reward_nosedive_non_gas"]
    assert info_g["reward_nosedive_non_gas"] == 0.0


def test_action_aware_stagnation_penalizes_planted_coast_and_brake_not_gas() -> None:
    """When stagnant and planted, BRAKE > COAST > GAS (0.0) so no_progress_seconds pushes GAS."""
    phys = load_physics_config(BLUE_PHYSICS_PATH)
    env = SyntheticHcrEnv(
        physics_config=phys,
        reward_config_path=BLUE_REWARD_PATH,
        telemetry_dim=TELEMETRY_V9_DIM,
        engine="box2d",
        mode="countryside_full",
        domain_randomization=False,
        action_delay=False,
        telemetry_noise=False,
        monotone_odometer=True,
        low_progress_stall_cost_per_second=0.40,
        low_progress_stall_grace_seconds=0.5,
        seed=9,
    )
    env.reset()
    # Hold planted at spawn until past stagnation grace
    for _ in range(15):
        env.step(0)
    assert env._no_progress_seconds > env.low_progress_stall_grace_seconds
    saved_max = env._max_hud_distance_m
    saved_np = env._no_progress_seconds
    saved_paid = env._low_progress_paid

    def _restore_stagnant() -> None:
        env.sim.chassis.position = (0.0, env.terrain.height(0.0) + 1.0)
        env.sim.chassis.angle = 0.0
        env.sim.chassis.linearVelocity = (0.0, 0.0)
        env.sim.chassis.angularVelocity = 0.0
        env._max_hud_distance_m = saved_max + 5.0
        env._no_progress_seconds = saved_np
        env._low_progress_paid = saved_paid

    _restore_stagnant()
    _, _, _, _, info_c = env.step(0)
    _restore_stagnant()
    _, _, _, _, info_b = env.step(2)
    _restore_stagnant()
    _, _, _, _, info_g = env.step(1)
    assert info_c["reward_low_progress_stall"] < 0.0
    assert info_b["reward_low_progress_stall"] < info_c["reward_low_progress_stall"]
    assert info_g["reward_low_progress_stall"] == 0.0


def test_backflip_non_brake_shaping_penalizes_coast_and_gas_not_brake() -> None:
    """Active backflip onset penalizes GAS > COAST > BRAKE (0.0) without hurting planted climbs."""
    phys = load_physics_config(BLUE_PHYSICS_PATH)
    env = SyntheticHcrEnv(
        physics_config=phys,
        reward_config_path=BLUE_REWARD_PATH,
        telemetry_dim=TELEMETRY_V9_DIM,
        engine="box2d",
        mode="steep_crest_and_trough",
        domain_randomization=False,
        action_delay=False,
        telemetry_noise=False,
        backflip_non_brake_cost_per_second=0.70,
        seed=11,
    )
    env.reset()

    def _set_backflip_onset() -> None:
        env.sim.chassis.position = (5.0, 12.0)
        env.sim.chassis.angle = math.radians(65.0)
        env.sim.chassis.angularVelocity = math.radians(90.0)
        env.sim.chassis.linearVelocity = (6.0, 0.5)
        env.sim.rear_wheel.position = (4.4, 10.8)
        env.sim.front_wheel.position = (5.6, 13.1)

    _set_backflip_onset()
    _, _, _, _, info_c = env.step(0)
    _set_backflip_onset()
    _, _, _, _, info_g = env.step(1)
    _set_backflip_onset()
    _, _, _, _, info_b = env.step(2)
    assert info_c["reward_backflip_non_brake"] < 0.0
    assert info_g["reward_backflip_non_brake"] < info_c["reward_backflip_non_brake"]
    assert info_b["reward_backflip_non_brake"] == 0.0


def test_rapid_pitch_down_at_positive_angle_suppresses_wheel_lift_and_favors_gas() -> None:
    """Rapid forward pitch-over (e.g. +25 deg, -180 deg/s) suppresses GAS wheel-lift penalty and penalizes BRAKE > COAST > GAS."""
    phys = load_physics_config(BLUE_PHYSICS_PATH)
    env = SyntheticHcrEnv(
        physics_config=phys,
        reward_config_path=BLUE_REWARD_PATH,
        telemetry_dim=TELEMETRY_V9_DIM,
        engine="box2d",
        mode="steep_crest_and_trough",
        domain_randomization=False,
        action_delay=False,
        telemetry_noise=False,
        nosedive_non_gas_cost_per_second=0.85,
        backflip_non_brake_cost_per_second=0.55,
        seed=13,
    )
    env.reset()

    def _set_rapid_pitch_down() -> None:
        env.sim.chassis.position = (5.0, 12.0)
        env.sim.chassis.angle = math.radians(25.0)
        env.sim.chassis.angularVelocity = math.radians(-180.0)
        env.sim.chassis.linearVelocity = (8.0, -0.5)
        env.sim.rear_wheel.position = (3.9, 11.1)
        env.sim.front_wheel.position = (6.1, 12.1)

    _set_rapid_pitch_down()
    _, _, _, _, info_c = env.step(0)
    _set_rapid_pitch_down()
    _, _, _, _, info_b = env.step(2)
    _set_rapid_pitch_down()
    _, _, _, _, info_g = env.step(1)
    assert info_c["reward_nosedive_non_gas"] < 0.0
    assert info_b["reward_nosedive_non_gas"] < info_c["reward_nosedive_non_gas"]
    assert info_g["reward_nosedive_non_gas"] == 0.0
    assert info_g["wheel_lift_throttle_penalty"] == 0.0
    assert info_g["reward_backflip_non_brake"] == 0.0


def test_crest_lip_overhang_at_nonnegative_omega_suppresses_air_cost_and_penalizes_brake() -> None:
    """Level/low-pitch downhill crest overhang (even before nose-down spin begins) penalizes BRAKE > COAST > GAS."""
    from dawn_rl.sim.terrain import TerrainSegment

    phys = load_physics_config(BLUE_PHYSICS_PATH)
    # Flat crest up to x=10m, then steep -35 deg downhill drop from x=10m onward
    dx = 0.5
    x_min = -10.0
    heights = []
    for i in range(400):
        x = x_min + i * dx
        y = 0.0 if x <= 10.0 else -(x - 10.0) * math.tan(math.radians(35.0))
        heights.append(y)
    seg = TerrainSegment(mode="steep_crest_and_trough", seed=1, dx=dx, x_min=x_min, heights=heights, fuel_cans=[])

    env = SyntheticHcrEnv(
        physics_config=phys,
        reward_config_path=BLUE_REWARD_PATH,
        telemetry_dim=TELEMETRY_V9_DIM,
        engine="box2d",
        mode="steep_crest_and_trough",
        domain_randomization=False,
        action_delay=False,
        telemetry_noise=False,
        nosedive_non_gas_cost_per_second=0.85,
        backflip_non_brake_cost_per_second=0.55,
        seed=17,
    )
    env.reset()
    env.terrain = seg
    env.sim.terrain = seg

    def _set_crest_lip() -> None:
        # Rear wheel near crest edge (x~9.8), front wheel overhanging -35 deg drop (x~12.5)
        env.sim.chassis.position = (11.2, 0.45)
        env.sim.chassis.angle = math.radians(8.0)
        env.sim.chassis.angularVelocity = math.radians(15.0)
        env.sim.chassis.linearVelocity = (7.0, -0.5)
        env.sim.rear_wheel.position = (9.85, 0.35)
        env.sim.front_wheel.position = (12.45, 0.55)

    _set_crest_lip()
    _, _, _, _, info_c = env.step(0)
    _set_crest_lip()
    _, _, _, _, info_b = env.step(2)
    _set_crest_lip()
    _, _, _, _, info_g = env.step(1)
    assert info_b["reward_nosedive_non_gas"] < info_c["reward_nosedive_non_gas"] < 0.0
    assert info_g["reward_nosedive_non_gas"] > 0.0
    assert info_g["wheel_lift_throttle_penalty"] == 0.0
    assert info_g["reward_air_balance"] == 0.0


def test_front_wheel_only_nosedive_brake_pitches_nose_down() -> None:
    """Front-wheel-only nosedive braking pitches nose down (endo) while GAS pitches nose up."""
    from dawn_rl.sim.box2d_physics import Box2DHcrVehicleSim
    from dawn_rl.sim.terrain import TerrainSegment

    phys = load_physics_config(BLUE_PHYSICS_PATH)
    flat = TerrainSegment(mode="flat", seed=0, dx=0.5, x_min=-20.0, heights=[0.0] * 400, fuel_cans=[])

    def _run_probe(action: int) -> float:
        sim = Box2DHcrVehicleSim(flat, phys)
        th = math.radians(-32.0)
        ct, st = math.cos(th), math.sin(th)
        cy = 0.45 - (phys.front_wheel_x_m * st + (-0.58) * ct)
        sim.chassis.position = (10.0, cy)
        sim.chassis.angle = th
        for b, lx, ly in (
            (sim.rear_wheel, phys.rear_wheel_x_m, -0.58),
            (sim.front_wheel, phys.front_wheel_x_m, -0.58),
            (sim.torso, phys.head_local_x_m, 0.42),
            (sim.head, phys.head_local_x_m, phys.head_local_y_m),
        ):
            b.position = (10.0 + lx * ct - ly * st, cy + lx * st + ly * ct)
            b.angle = th
            b.linearVelocity = (8.0, 0.0)
            b.angularVelocity = math.radians(-90.0)
        sim.chassis.linearVelocity = (8.0, 0.0)
        sim.chassis.angularVelocity = math.radians(-90.0)
        sim.step_physics(action, 1.0 / 60.0)
        assert sim.listener.rear_contacts == 0 and sim.listener.front_contacts > 0
        w0 = math.degrees(sim.chassis.angularVelocity)
        for _ in range(6):
            sim.step_physics(action, 1.0 / 60.0)
        w1 = math.degrees(sim.chassis.angularVelocity)
        return (w1 - w0) / 0.1

    alpha_g = _run_probe(1)
    alpha_b = _run_probe(2)
    assert alpha_b < 0.0, f"expected front-only BRAKE to pitch nose down, got {alpha_b:.1f}"
    assert alpha_g > 300.0, f"expected front-only GAS to recover nose up, got {alpha_g:.1f}"


def test_crest_lip_overhang_extends_to_high_positive_crest_pitch() -> None:
    """Crest-lip overhang at +28..+35 deg over a steep drop penalizes BRAKE and suppresses wheel-lift GAS cost."""
    from dawn_rl.sim.terrain import TerrainSegment

    phys = load_physics_config(BLUE_PHYSICS_PATH)
    dx = 0.5
    x_min = -10.0
    heights = [
        0.0 if (x_min + i * dx) <= 10.0 else -((x_min + i * dx) - 10.0) * math.tan(math.radians(40.0))
        for i in range(400)
    ]
    seg = TerrainSegment(mode="steep_crest_and_trough", seed=2, dx=dx, x_min=x_min, heights=heights, fuel_cans=[])
    env = SyntheticHcrEnv(
        physics_config=phys,
        reward_config_path=BLUE_REWARD_PATH,
        telemetry_dim=TELEMETRY_V9_DIM,
        engine="box2d",
        mode="steep_crest_and_trough",
        domain_randomization=False,
        action_delay=False,
        telemetry_noise=False,
        nosedive_non_gas_cost_per_second=0.90,
        backflip_non_brake_cost_per_second=0.55,
        seed=23,
    )
    env.reset()
    env.terrain = seg
    env.sim.terrain = seg

    def _set_high_crest_lip() -> None:
        th = math.radians(30.0)
        ct, st = math.cos(th), math.sin(th)
        cx, cy = 11.2, 1.05
        env.sim.chassis.position = (cx, cy)
        env.sim.chassis.angle = th
        env.sim.chassis.angularVelocity = math.radians(10.0)
        env.sim.chassis.linearVelocity = (6.0, -0.4)
        for body, lx, ly in (
            (env.sim.rear_wheel, phys.rear_wheel_x_m, -0.58),
            (env.sim.front_wheel, phys.front_wheel_x_m, -0.58),
            (env.sim.torso, phys.head_local_x_m, 0.42),
            (env.sim.head, phys.head_local_x_m, phys.head_local_y_m),
        ):
            body.position = (cx + lx * ct - ly * st, cy + lx * st + ly * ct)
            body.angle = th
            body.linearVelocity = (6.0, -0.4)
            body.angularVelocity = math.radians(10.0)
        env.sim.listener.head_hit_ground = False
        env.sim.state.terminated = False
        env.sim.state.termination_cause = None

    _set_high_crest_lip()
    _, _, _, _, info_b = env.step(2)
    _set_high_crest_lip()
    _, _, _, _, info_g = env.step(1)
    assert info_b["reward_nosedive_non_gas"] < 0.0
    assert info_g["reward_nosedive_non_gas"] > 0.0
    assert info_g["wheel_lift_throttle_penalty"] == 0.0
    assert info_g["reward_backflip_non_brake"] == 0.0


def test_anchor_kl_row_weights_masks_crest_and_stagnation_rows() -> None:
    """_anchor_kl_row_weights zeros crest-overhang, crest-pitchdown, and stagnation rows while keeping healthy rows."""
    from dawn_rl.sim.trainer import _anchor_kl_row_weights

    tel = torch.zeros((24, TELEMETRY_V9_DIM), dtype=torch.float32)
    # Rows 0..19: healthy flat cruise (pose_cos=1, pose_valid=1, ground_valid=1)
    tel[:20, 1] = 1.0
    tel[:20, 4] = 1.0
    tel[:20, 23] = 1.0
    # Row 20: crest-lip overhang (+20 deg, slA=-35 deg, fC=3.0)
    tel[20, 0] = math.sin(math.radians(20.0))
    tel[20, 1] = math.cos(math.radians(20.0))
    tel[20, 4] = 1.0
    tel[20, 21] = -35.0 / 45.0
    tel[20, 23] = 1.0
    tel[20, 24] = 3.0 / 4.0
    # Row 21: crest-drop pitch-down (+30 deg, omega=-70 deg/s, slA=-30 deg)
    tel[21, 0] = math.sin(math.radians(30.0))
    tel[21, 1] = math.cos(math.radians(30.0))
    tel[21, 2] = -70.0 / 180.0
    tel[21, 4] = 1.0
    tel[21, 21] = -30.0 / 45.0
    tel[21, 23] = 1.0
    # Row 22: stagnation (no_progress_s = 4.0s -> slot 10 = 0.8)
    tel[22, 1] = 1.0
    tel[22, 4] = 1.0
    tel[22, 10] = 0.8
    tel[22, 23] = 1.0
    # Row 23: true backflip onset (+65 deg, omega=+90 deg/s) -> MUST remain anchored (1.0)
    tel[23, 0] = math.sin(math.radians(65.0))
    tel[23, 1] = math.cos(math.radians(65.0))
    tel[23, 2] = 90.0 / 180.0
    tel[23, 4] = 1.0
    tel[23, 23] = 1.0
    tel[23, 24] = 3.5 / 4.0

    w = _anchor_kl_row_weights(tel)
    assert float(w[:20].sum().item()) == 20.0
    assert float(w[20].item()) == 0.0
    assert float(w[21].item()) == 0.0
    assert float(w[22].item()) == 0.0
    assert float(w[23].item()) == 1.0


def test_box2d_steep_uphill_full_gas_climbs_without_instant_backflip() -> None:
    """On a 35 deg hill, 100% GAS climbs cleanly without artificial backflip and beats hesitant 75% GAS."""
    from dawn_rl.sim.box2d_physics import Box2DHcrVehicleSim
    from dawn_rl.sim.terrain import TerrainSegment

    phys = load_physics_config(BLUE_PHYSICS_PATH)
    s_tan = math.tan(math.radians(35.0))
    heights = [0.0 if (i * 0.5 - 20.0) < 10.0 else ((i * 0.5 - 20.0) - 10.0) * s_tan for i in range(400)]

    def _run_climb(pattern: list[int]) -> tuple[float, str | None]:
        terr = TerrainSegment(mode="test", seed=0, dx=0.5, x_min=-20.0, heights=heights, fuel_cans=[], start_x=25.0)
        sim = Box2DHcrVehicleSim(terr, phys)
        sim.reset(initial_speed_mps=0.0)
        x0 = sim.state.x
        for step in range(100):
            act = pattern[step % len(pattern)]
            for _ in range(3):
                sim.step_physics(act, 1.0 / 60.0)
                if sim.state.terminated:
                    break
            if sim.state.terminated:
                break
        return sim.state.x - x0, sim.state.termination_cause

    dx_full, cause_full = _run_climb([1] * 20)
    dx_hesitant, cause_hes = _run_climb([1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 2])
    assert cause_full is None, f"expected 35 deg 100% GAS climb not to flip, got {cause_full}"
    assert dx_full > dx_hesitant + 2.0, f"expected 100% GAS ({dx_full:.1f}m) to beat 75% GAS ({dx_hesitant:.1f}m)"

    # Flat full-GAS launch must still flip (flat wheelie physics preserved)
    flat = TerrainSegment(mode="flat", seed=0, dx=0.5, x_min=-20.0, heights=[0.0] * 400, fuel_cans=[], start_x=0.0)
    sim_flat = Box2DHcrVehicleSim(flat, phys)
    sim_flat.reset()
    for _ in range(240):
        sim_flat.step_physics(1, 1.0 / 60.0)
        if sim_flat.state.terminated:
            break
    assert sim_flat.state.terminated and sim_flat.state.termination_cause == "flip"


def test_airborne_steep_drop_crest_suppresses_air_balance_and_penalizes_brake() -> None:
    """Low-altitude airborne launch off a -45 deg drop cliff (ang=+25 deg, omega=+80 deg/s) suppresses air cost and penalizes BRAKE."""
    from dawn_rl.sim.terrain import TerrainSegment

    phys = load_physics_config(BLUE_PHYSICS_PATH)
    dx = 0.5
    x_min = -10.0
    heights = [
        0.0 if (x_min + i * dx) <= 10.0 else -((x_min + i * dx) - 10.0) * math.tan(math.radians(45.0))
        for i in range(400)
    ]
    seg = TerrainSegment(mode="steep_crest_and_trough", seed=5, dx=dx, x_min=x_min, heights=heights, fuel_cans=[])
    env = SyntheticHcrEnv(
        physics_config=phys,
        reward_config_path=BLUE_REWARD_PATH,
        telemetry_dim=TELEMETRY_V9_DIM,
        engine="box2d",
        mode="steep_crest_and_trough",
        domain_randomization=False,
        action_delay=False,
        telemetry_noise=False,
        nosedive_non_gas_cost_per_second=0.95,
        backflip_non_brake_cost_per_second=0.55,
        seed=29,
    )
    env.reset()
    env.terrain = seg
    env.sim.terrain = seg

    def _set_airborne_cliff_crest() -> None:
        th = math.radians(24.0)
        ct, st = math.cos(th), math.sin(th)
        cx, cy = 11.4, 0.85
        env.sim.chassis.position = (cx, cy)
        env.sim.chassis.angle = th
        env.sim.chassis.angularVelocity = math.radians(75.0)
        env.sim.chassis.linearVelocity = (6.5, -0.3)
        for body, lx, ly in (
            (env.sim.rear_wheel, phys.rear_wheel_x_m, -0.58),
            (env.sim.front_wheel, phys.front_wheel_x_m, -0.58),
            (env.sim.torso, phys.head_local_x_m, 0.42),
            (env.sim.head, phys.head_local_x_m, phys.head_local_y_m),
        ):
            body.position = (cx + lx * ct - ly * st, cy + lx * st + ly * ct)
            body.angle = th
            body.linearVelocity = (6.5, -0.3)
            body.angularVelocity = math.radians(75.0)
        env.sim.listener.rear_contacts = 0
        env.sim.listener.front_contacts = 0
        env.sim.listener.head_hit_ground = False
        env.sim.state.terminated = False
        env.sim.state.termination_cause = None

    _set_airborne_cliff_crest()
    _, _, _, _, info_b = env.step(2)
    _set_airborne_cliff_crest()
    _, _, _, _, info_g = env.step(1)
    assert info_b["reward_nosedive_non_gas"] < 0.0
    assert info_g["reward_nosedive_non_gas"] > 0.0
    assert info_g["reward_air_balance"] == 0.0
    assert info_g["wheel_lift_throttle_penalty"] == 0.0


def test_anchor_kl_masks_steep_planted_uphill_and_steep_drop_crest() -> None:
    """_anchor_kl_row_weights also masks steep planted uphill and steep drop crest (+25 deg, omega=+80 deg/s)."""
    from dawn_rl.sim.trainer import _anchor_kl_row_weights

    tel = torch.zeros((24, TELEMETRY_V9_DIM), dtype=torch.float32)
    tel[:20, 1] = 1.0
    tel[:20, 4] = 1.0
    tel[:20, 23] = 1.0
    # Row 20: steep planted uphill (+34 deg, sl_u=+34 deg, fc=0.3, pvt=0)
    tel[20, 0] = math.sin(math.radians(34.0))
    tel[20, 1] = math.cos(math.radians(34.0))
    tel[20, 4] = 1.0
    tel[20, 20] = 34.0 / 45.0
    tel[20, 22] = 0.0
    tel[20, 23] = 1.0
    tel[20, 24] = 0.3 / 4.0
    # Row 21: steep drop crest launch (+25 deg, omega=+80 deg/s, sl_a=-45 deg, fc=2.4)
    tel[21, 0] = math.sin(math.radians(25.0))
    tel[21, 1] = math.cos(math.radians(25.0))
    tel[21, 2] = 80.0 / 180.0
    tel[21, 4] = 1.0
    tel[21, 16] = 1.0
    tel[21, 21] = -45.0 / 45.0
    tel[21, 23] = 1.0
    tel[21, 24] = 2.4 / 4.0
    # Row 22: moderate uphill wheelie (+36 deg, sl_u=+12 deg, pvt=+24 deg, fc=1.8) -> MUST stay anchored
    tel[22, 0] = math.sin(math.radians(36.0))
    tel[22, 1] = math.cos(math.radians(36.0))
    tel[22, 4] = 1.0
    tel[22, 20] = 12.0 / 45.0
    tel[22, 22] = 24.0 / 90.0
    tel[22, 23] = 1.0
    tel[22, 24] = 1.8 / 4.0
    # Row 23: backflip onset (+65 deg, omega=+90 deg/s) -> MUST stay anchored
    tel[23, 0] = math.sin(math.radians(65.0))
    tel[23, 1] = math.cos(math.radians(65.0))
    tel[23, 2] = 90.0 / 180.0
    tel[23, 4] = 1.0
    tel[23, 23] = 1.0
    tel[23, 24] = 3.5 / 4.0

    w = _anchor_kl_row_weights(tel)
    assert float(w[:20].sum().item()) == 20.0
    assert float(w[20].item()) == 0.0
    assert float(w[21].item()) == 0.0
    assert float(w[22].item()) == 1.0
    assert float(w[23].item()) == 1.0


def test_backflip_shaping_covers_steep_wheelie_explosive_kick_and_high_pitch_gas() -> None:
    """Backflip shaping arrests steep-hill wheelies, explosive valley kicks, and high-pitch GAS while leaving planted climbs free."""
    from dawn_rl.sim.terrain import TerrainSegment

    phys = load_physics_config(BLUE_PHYSICS_PATH)
    s_tan = math.tan(math.radians(36.0))
    heights = [0.0 if (i * 0.5 - 20.0) < 10.0 else ((i * 0.5 - 20.0) - 10.0) * s_tan for i in range(400)]
    seg = TerrainSegment(mode="steep_hill_climb_drills", seed=11, dx=0.5, x_min=-20.0, heights=heights, fuel_cans=[])
    env = SyntheticHcrEnv(
        physics_config=phys,
        reward_config_path=BLUE_REWARD_PATH,
        telemetry_dim=TELEMETRY_V9_DIM,
        engine="box2d",
        mode="steep_hill_climb_drills",
        domain_randomization=False,
        action_delay=False,
        telemetry_noise=False,
        nosedive_non_gas_cost_per_second=0.95,
        backflip_non_brake_cost_per_second=0.85,
        seed=31,
    )
    env.reset()
    env.terrain = seg
    env.sim.terrain = seg

    def _place(x: float, y_above_ground: float, ang_deg: float, omega_deg_s: float) -> None:
        th = math.radians(ang_deg)
        ct, st = math.cos(th), math.sin(th)
        gy = seg.height(x)
        cy = gy + phys.wheel_radius_m + 0.58 + y_above_ground
        env.sim.chassis.position = (x, cy)
        env.sim.chassis.angle = th
        env.sim.chassis.angularVelocity = math.radians(omega_deg_s)
        env.sim.chassis.linearVelocity = (2.0, 0.0)
        for body, lx, ly in (
            (env.sim.rear_wheel, phys.rear_wheel_x_m, -0.58),
            (env.sim.front_wheel, phys.front_wheel_x_m, -0.58),
            (env.sim.torso, phys.head_local_x_m, 0.42),
            (env.sim.head, phys.head_local_x_m, phys.head_local_y_m),
        ):
            body.position = (x + lx * ct - ly * st, cy + lx * st + ly * ct)
            body.angle = th
            body.linearVelocity = (2.0, 0.0)
            body.angularVelocity = math.radians(omega_deg_s)
        env.sim.listener.rear_contacts = 0
        env.sim.listener.front_contacts = 0
        env.sim.listener.head_hit_ground = False
        env.sim.state.terminated = False
        env.sim.state.termination_cause = None

    # 1) Explosive pitch-up kick (ang=30 deg, omega=+260 deg/s) penalizes GAS and COAST, never BRAKE
    _place(22.0, 0.8, 30.0, 260.0)
    _, _, _, _, info_kick_g = env.step(1)
    _place(22.0, 0.8, 30.0, 260.0)
    _, _, _, _, info_kick_b = env.step(2)
    assert info_kick_g["reward_backflip_non_brake"] < 0.0
    assert info_kick_b["reward_backflip_non_brake"] == 0.0

    # 2) Steep-uphill wheelie rise (ang=56 deg on 36 deg slope, fc>1.35, omega=+45 deg/s) penalizes GAS
    _place(24.0, 1.4, 56.0, 45.0)
    _, _, _, _, info_sw_g = env.step(1)
    assert info_sw_g["reward_backflip_non_brake"] < 0.0

    # 3) High-pitch GAS re-application during slow recovery (ang=66 deg, omega=-30 deg/s) penalizes GAS, allows COAST
    _place(24.0, 1.8, 66.0, -30.0)
    _, _, _, _, info_rec_g = env.step(1)
    _place(24.0, 1.8, 66.0, -30.0)
    _, _, _, _, info_rec_c = env.step(0)
    assert info_rec_g["reward_backflip_non_brake"] < 0.0
    assert info_rec_c["reward_backflip_non_brake"] == 0.0

    # 4) Extreme backflip angle (ang=82 deg, omega=-15 deg/s) penalizes BOTH GAS and COAST
    _place(24.0, 2.2, 82.0, -15.0)
    _, _, _, _, info_ext_c = env.step(0)
    _place(24.0, 2.2, 82.0, -15.0)
    _, _, _, _, info_ext_g = env.step(1)
    assert info_ext_c["reward_backflip_non_brake"] < 0.0
    assert info_ext_g["reward_backflip_non_brake"] < info_ext_c["reward_backflip_non_brake"]


def test_anchor_kl_masks_steep_wheelie_explosive_pitch_up_and_extreme_backflip() -> None:
    """_anchor_kl_row_weights masks steep-uphill wheelies, explosive kicks, and >=72 deg backflips while keeping flat 65 deg anchored."""
    from dawn_rl.sim.trainer import _anchor_kl_row_weights

    tel = torch.zeros((24, TELEMETRY_V9_DIM), dtype=torch.float32)
    tel[:20, 1] = 1.0
    tel[:20, 4] = 1.0
    tel[:20, 23] = 1.0
    # Row 20: steep-uphill wheelie (+58 deg, sl_a=+32 deg, fc=3.0, omega=+40 deg/s)
    tel[20, 0] = math.sin(math.radians(58.0))
    tel[20, 1] = math.cos(math.radians(58.0))
    tel[20, 2] = 40.0 / 180.0
    tel[20, 4] = 1.0
    tel[20, 21] = 32.0 / 45.0
    tel[20, 23] = 1.0
    tel[20, 24] = 3.0 / 4.0
    # Row 21: explosive valley pitch-up (+26 deg, omega=+280 deg/s)
    tel[21, 0] = math.sin(math.radians(26.0))
    tel[21, 1] = math.cos(math.radians(26.0))
    tel[21, 2] = 280.0 / 180.0
    tel[21, 4] = 1.0
    tel[21, 23] = 1.0
    # Row 22: extreme backflip angle (+80 deg, omega=-20 deg/s)
    tel[22, 0] = math.sin(math.radians(80.0))
    tel[22, 1] = math.cos(math.radians(80.0))
    tel[22, 2] = -20.0 / 180.0
    tel[22, 4] = 1.0
    tel[22, 23] = 1.0
    # Row 23: flat-ground backflip onset (+65 deg, sl_a=0, omega=+90 deg/s) -> MUST remain anchored
    tel[23, 0] = math.sin(math.radians(65.0))
    tel[23, 1] = math.cos(math.radians(65.0))
    tel[23, 2] = 90.0 / 180.0
    tel[23, 4] = 1.0
    tel[23, 23] = 1.0
    tel[23, 24] = 3.5 / 4.0

    w = _anchor_kl_row_weights(tel)
    assert float(w[:20].sum().item()) == 20.0
    assert float(w[20].item()) == 0.0
    assert float(w[21].item()) == 0.0
    assert float(w[22].item()) == 0.0
    assert float(w[23].item()) == 1.0


def test_box2d_wheelie_pose_perturbation_separates_brake_recovery_from_gas_flip() -> None:
    """Steep-uphill wheelie/kick recovery pose flips on GAS and recovers cleanly on BRAKE."""
    from dawn_rl.sim.box2d_physics import Box2DHcrVehicleSim
    from dawn_rl.sim.terrain import generate_terrain

    phys = load_physics_config(BLUE_PHYSICS_PATH)
    terr = generate_terrain("steep_hill_climb_drills", seed=123, length_m=600.0)
    x_hill = next(
        terr.x_min + i * terr.dx
        for i in range(40, 1000)
        if (terr.x_min + i * terr.dx) >= 20.0
        and terr.slope_fit_deg(terr.x_min + i * terr.dx - 1.5, terr.x_min + i * terr.dx + 1.5) >= 22.0
        and terr.slope_fit_deg(terr.x_min + i * terr.dx + 1.4, terr.x_min + i * terr.dx + 5.2) >= 20.0
    )

    def _roll(ang: float, om: float, spd: float, brake_recover: bool) -> str | None:
        sim = Box2DHcrVehicleSim(terr, phys)
        sim.set_wheelie_pose(x_hill=x_hill, angle_deg=ang, omega_deg_s=om, speed_mps=spd)
        for _ in range(40):
            act = (2 if math.degrees(sim.state.theta) > 35.0 else 1) if brake_recover else 1
            for _ in range(3):
                sim.step_physics(act, 1.0 / 60.0)
                if sim.state.terminated:
                    break
            if sim.state.terminated:
                break
        return sim.state.termination_cause

    assert _roll(64.0, 60.0, 2.0, brake_recover=False) == "flip"
    assert _roll(64.0, 60.0, 2.0, brake_recover=True) is None
    assert _roll(34.0, 260.0, 6.0, brake_recover=False) == "flip"
    assert _roll(34.0, 260.0, 6.0, brake_recover=True) is None


def test_box2d_rear_wheel_high_speed_brake_slam_scales_with_speed() -> None:
    """Rear-wheel-only braking at high forward speed produces stronger nose-slam than at low speed."""
    from dawn_rl.sim.box2d_physics import Box2DHcrVehicleSim
    from dawn_rl.sim.terrain import TerrainSegment

    phys = load_physics_config(BLUE_PHYSICS_PATH)
    xs = [-20.0 + i * 0.5 for i in range(400)]
    hs = [0.0 if x < 0.0 else -x * math.tan(math.radians(16.0)) for x in xs]
    terr = TerrainSegment(mode="crest_slam", seed=0, dx=0.5, x_min=-20.0, heights=hs, fuel_cans=[])

    def _brake_omega(speed_mps: float) -> float:
        sim = Box2DHcrVehicleSim(terr, phys)
        sim.set_wheelie_pose(x_hill=0.0, angle_deg=60.0, omega_deg_s=0.0, speed_mps=speed_mps)
        # Settle rear wheel onto ground for 2 substeps before braking
        for _ in range(2):
            sim.step_physics(0, 1.0 / 60.0)
        for _ in range(3):
            for _ in range(3):
                sim.step_physics(2, 1.0 / 60.0)
        return math.degrees(sim.state.omega)

    om_slow = _brake_omega(1.0)
    om_fast = _brake_omega(11.0)
    assert om_fast < om_slow - 60.0
    assert om_fast <= -180.0


def test_steep_hill_climb_drills_include_sharp_steep_crest_lips() -> None:
    """steep_hill_climb_drills exposes planted steep-uphill crest lips (sU>=18, sA<=-5)."""
    from dawn_rl.sim.terrain import generate_terrain

    found = 0
    for seed in range(6):
        terr = generate_terrain("steep_hill_climb_drills", seed=700 + seed, length_m=800.0)
        for idx in range(40, min(len(terr.heights) - 40, 1400), 2):
            xh = terr.x_min + idx * terr.dx
            if xh < 18.0:
                continue
            if (
                terr.slope_fit_deg(xh - 1.5, xh + 1.5) >= 18.0
                and terr.slope_fit_deg(xh + 1.4, xh + 5.2) <= -5.0
            ):
                found += 1
    assert found >= 10


def test_steep_crest_lip_and_high_angle_nose_slam_shaping() -> None:
    """Planted steep crest lip penalizes COAST/BRAKE; high-angle nose slam favors GAS."""
    from dawn_rl.sim.env import SyntheticHcrEnv

    phys = load_physics_config(BLUE_PHYSICS_PATH)
    env = SyntheticHcrEnv(
        physics_config=phys,
        telemetry_dim=27,
        engine="box2d",
        mode="double_crest_traps",
        domain_randomization=False,
        action_delay=False,
        telemetry_noise=False,
        grounded_low_speed_brake_cost_per_second=0.40,
        planted_uphill_coast_cost_per_second=0.95,
        nosedive_non_gas_cost_per_second=0.95,
        backflip_non_brake_cost_per_second=1.15,
        seed=42,
    )
    env.reset()

    def _eval_at_meas(meas_override: dict, action: int) -> dict:
        orig_step = env.sim.step_physics
        env.sim.step_physics = lambda _act, _dt: dict(meas_override)
        try:
            _, _, _, _, info = env.step(action)
        finally:
            env.sim.step_physics = orig_step
        return info

    # 1) Planted steep crest lip (sU=+34, sA=-22, ang=+35, fC=0.2, spd=2.0)
    lip_meas = {
        "distance_m": 100.0,
        "virtual_distance_m": 620.0,
        "fuel_fraction": 0.70,
        "body_angle_deg": 35.0,
        "rpm_norm": 0.4,
        "speed_mps": 2.0,
        "omega_deg_s": 5.0,
        "rear_wheel_omega": -4.0,
        "front_wheel_omega": -4.0,
        "refuel_detected": False,
        "terminated": False,
        "termination_cause": None,
        "outcome_observation_captured_at": 1.0,
        "ground": {
            "ground_valid": True,
            "rear_clearance_radii": 0.1,
            "front_clearance_radii": 0.2,
            "min_wheel_clearance_radii": 0.1,
            "max_wheel_clearance_radii": 0.2,
            "airborne": False,
            "single_wheel_contact": False,
            "terrain_slope_under_deg": 34.0,
            "terrain_slope_ahead_deg": -22.0,
            "valid_terrain_fraction": 1.0,
        },
    }
    info_c = _eval_at_meas(lip_meas, 0)
    lip_meas["outcome_observation_captured_at"] = 1.05
    info_g = _eval_at_meas(lip_meas, 1)
    lip_meas["outcome_observation_captured_at"] = 1.10
    info_b = _eval_at_meas(lip_meas, 2)
    assert info_c["reward_uphill_coast"] < -0.10
    assert info_b["reward_low_speed_brake"] < info_c["reward_uphill_coast"]
    assert info_g["reward_uphill_coast"] > 0.0
    assert info_g["reward_low_speed_brake"] == 0.0

    # 2) High-angle rapid nose-slam (ang=+52, w=-215, sA=-15, fC=2.5)
    slam_meas = dict(lip_meas)
    slam_meas["body_angle_deg"] = 52.0
    slam_meas["omega_deg_s"] = -215.0
    slam_meas["speed_mps"] = 11.0
    slam_meas["ground"] = dict(lip_meas["ground"])
    slam_meas["ground"].update({
        "front_clearance_radii": 2.5,
        "max_wheel_clearance_radii": 2.5,
        "single_wheel_contact": True,
        "terrain_slope_under_deg": -2.0,
        "terrain_slope_ahead_deg": -15.0,
    })
    slam_meas["outcome_observation_captured_at"] = 1.15
    s_c = _eval_at_meas(slam_meas, 0)
    slam_meas["outcome_observation_captured_at"] = 1.20
    s_g = _eval_at_meas(slam_meas, 1)
    slam_meas["outcome_observation_captured_at"] = 1.25
    s_b = _eval_at_meas(slam_meas, 2)
    assert s_g["reward_nosedive_non_gas"] == 0.0
    assert s_g["reward_backflip_non_brake"] == 0.0
    assert s_c["reward_nosedive_non_gas"] < -0.03
    assert s_b["reward_nosedive_non_gas"] < s_c["reward_nosedive_non_gas"]


def test_anchor_kl_mask_covers_steep_crest_lip_and_high_angle_nose_slam() -> None:
    """Anchor KL masks planted steep crest lips and high-angle rapid nose-slams."""
    from dawn_rl.sim.trainer import _anchor_kl_row_weights

    tel = torch.zeros((24, 27), dtype=torch.float32)
    for i in range(20):
        tel[i, 1] = 1.0
        tel[i, 4] = 1.0
        tel[i, 23] = 1.0
    # Row 20: planted steep crest lip (sU=+32, sA=-22, ang=+34, fC=0.2, pvt=+2) -> masked
    tel[20, 0] = math.sin(math.radians(34.0))
    tel[20, 1] = math.cos(math.radians(34.0))
    tel[20, 4] = 1.0
    tel[20, 20] = 32.0 / 45.0
    tel[20, 21] = -22.0 / 45.0
    tel[20, 22] = 2.0 / 90.0
    tel[20, 23] = 1.0
    tel[20, 24] = 0.2 / 4.0
    # Row 21: high-angle rapid nose-slam (ang=+52, w=-215) -> masked
    tel[21, 0] = math.sin(math.radians(52.0))
    tel[21, 1] = math.cos(math.radians(52.0))
    tel[21, 2] = -215.0 / 180.0
    tel[21, 4] = 1.0
    tel[21, 23] = 1.0
    # Row 22: steep-drop crest lip at fC=0.90 (ang=-1, sU=-24, sA=-28) -> masked
    tel[22, 0] = math.sin(math.radians(-1.0))
    tel[22, 1] = math.cos(math.radians(-1.0))
    tel[22, 4] = 1.0
    tel[22, 20] = -24.0 / 45.0
    tel[22, 21] = -28.0 / 45.0
    tel[22, 23] = 1.0
    tel[22, 24] = 0.90 / 4.0
    # Row 23: normal flat cruise -> stays anchored
    tel[23, 1] = 1.0
    tel[23, 4] = 1.0
    tel[23, 23] = 1.0

    w = _anchor_kl_row_weights(tel)
    assert float(w[:20].sum().item()) == 20.0
    assert float(w[20].item()) == 0.0
    assert float(w[21].item()) == 0.0
    assert float(w[22].item()) == 0.0
    assert float(w[23].item()) == 1.0


def test_steep_wall_reverse_escape_unpenalized_after_stall_only() -> None:
    """After >2.0s stall at <2.0 m/s on a steep wall (sU>=28 or sA>=32), BRAKE pays 0.0."""
    phys = load_physics_config(BLUE_PHYSICS_PATH)
    env = SyntheticHcrEnv(
        physics_config=phys,
        reward_config_path=BLUE_REWARD_PATH,
        telemetry_dim=TELEMETRY_V9_DIM,
        engine="box2d",
        mode="steep_hill_climb_drills",
        domain_randomization=False,
        action_delay=False,
        telemetry_noise=False,
        monotone_odometer=True,
        grounded_low_speed_brake_cost_per_second=0.45,
        planted_uphill_coast_cost_per_second=1.05,
        low_progress_stall_cost_per_second=0.55,
        low_progress_stall_grace_seconds=1.2,
        seed=51,
    )
    env.reset()

    def _eval_stall(
        *,
        no_progress_s: float,
        sl_u: float,
        sl_a: float,
        speed_mps: float,
        action: int,
        t_s: float,
    ) -> dict:
        env._max_hud_distance_m = 200.0
        env._prev_distance_m = 200.0
        env._no_progress_seconds = no_progress_s
        env._low_progress_paid = 0.0
        meas = {
            "distance_m": 199.0,
            "virtual_distance_m": 719.0,
            "fuel_fraction": 0.80,
            "body_angle_deg": sl_u,
            "rpm_norm": 0.3,
            "speed_mps": speed_mps,
            "omega_deg_s": 0.0,
            "rear_wheel_omega": 0.0,
            "front_wheel_omega": 0.0,
            "refuel_detected": False,
            "terminated": False,
            "termination_cause": None,
            "outcome_observation_captured_at": t_s,
            "ground": {
                "ground_valid": True,
                "rear_clearance_radii": 0.1,
                "front_clearance_radii": 0.15,
                "min_wheel_clearance_radii": 0.1,
                "max_wheel_clearance_radii": 0.15,
                "airborne": False,
                "single_wheel_contact": False,
                "terrain_slope_under_deg": sl_u,
                "terrain_slope_ahead_deg": sl_a,
                "valid_terrain_fraction": 1.0,
            },
        }
        orig_step = env.sim.step_physics
        env.sim.step_physics = lambda _act, _dt: dict(meas)
        try:
            _, _, _, _, info = env.step(action)
        finally:
            env.sim.step_physics = orig_step
        return info

    # 1) Stuck >2.0s on >=28 deg wall at <2.0 m/s: BRAKE pays 0 low-speed penalty and >=0 stall reward; COAST still pays stall.
    esc_b = _eval_stall(no_progress_s=2.4, sl_u=30.0, sl_a=36.0, speed_mps=0.1, action=2, t_s=3.0)
    assert esc_b["reward_low_speed_brake"] == 0.0
    assert esc_b["reward_low_progress_stall"] >= 0.0
    esc_c = _eval_stall(no_progress_s=2.4, sl_u=30.0, sl_a=36.0, speed_mps=0.1, action=0, t_s=3.05)
    assert esc_c["reward_low_progress_stall"] < 0.0

    # 2) Triggered via slope_ahead >= 32 deg while slope_under < 28 deg: BRAKE also pays 0.
    esc_sa = _eval_stall(no_progress_s=2.4, sl_u=22.0, sl_a=34.0, speed_mps=0.2, action=2, t_s=3.10)
    assert esc_sa["reward_low_speed_brake"] == 0.0
    assert esc_sa["reward_low_progress_stall"] >= 0.0

    # 3) Stall <=2.0s on steep wall: normal brake penalties stay active.
    early_b = _eval_stall(no_progress_s=1.5, sl_u=30.0, sl_a=36.0, speed_mps=0.1, action=2, t_s=3.15)
    assert early_b["reward_low_speed_brake"] < 0.0
    assert early_b["reward_low_progress_stall"] < 0.0

    # 4) Stall >2.0s on gentler slope (<28 deg under and <32 deg ahead): normal brake penalties stay active.
    gentle_b = _eval_stall(no_progress_s=2.4, sl_u=20.0, sl_a=24.0, speed_mps=0.1, action=2, t_s=3.20)
    assert gentle_b["reward_low_speed_brake"] < 0.0
    assert gentle_b["reward_low_progress_stall"] < 0.0

    # 5) Moving >=2.0 m/s on steep wall: normal brake penalty stays active.
    fast_b = _eval_stall(no_progress_s=2.4, sl_u=30.0, sl_a=36.0, speed_mps=3.0, action=2, t_s=3.25)
    assert fast_b["reward_low_speed_brake"] < 0.0


def test_garage_blue_all_envs_includes_steep_bowl_escape_weight() -> None:
    """garage_blue_all_envs samples steep_bowl_escape near its 8% weight."""
    from dawn_rl.sim.terrain import generate_terrain

    counts: dict[str, int] = {}
    n_samples = 500
    for seed in range(1, n_samples + 1):
        seg = generate_terrain("garage_blue_all_envs", seed=seed, length_m=120.0)
        counts[seg.mode] = counts.get(seg.mode, 0) + 1
    bowl_frac = counts.get("steep_bowl_escape", 0) / n_samples
    assert 0.12 <= bowl_frac <= 0.25, f"expected ~0.18 steep_bowl_escape share, got {bowl_frac:.3f}"


def test_high_angle_nose_slam_recovery_drill_spawn() -> None:
    """High-angle crest nose-slam drill spawns with domain_randomization=True and never during eval."""
    phys = load_physics_config(BLUE_PHYSICS_PATH)

    # Eval mode (domain_randomization=False) must never spawn the 2.0s nose-slam drill.
    eval_env = SyntheticHcrEnv(
        physics_config=phys,
        reward_config_path=BLUE_REWARD_PATH,
        telemetry_dim=TELEMETRY_V9_DIM,
        engine="box2d",
        mode="steep_crest_and_trough",
        max_episode_seconds=30.0,
        domain_randomization=False,
        action_delay=False,
        telemetry_noise=False,
        seed=101,
    )
    for _ in range(30):
        _, info = eval_env.reset()
        assert eval_env._episode_time_limit_s == 30.0
        assert abs(float(info["body_angle_deg"])) < 15.0

    # Training mode (domain_randomization=True) spawns the 2.0s high-angle nose-slam drill
    # on both steep_crest_and_trough and double_crest_traps.
    for drill_mode in ("steep_crest_and_trough", "double_crest_traps"):
        train_env = SyntheticHcrEnv(
            physics_config=phys,
            reward_config_path=BLUE_REWARD_PATH,
            telemetry_dim=TELEMETRY_V9_DIM,
            engine="box2d",
            mode=drill_mode,
            max_episode_seconds=30.0,
            domain_randomization=True,
            action_delay=False,
            telemetry_noise=False,
            seed=202,
        )
        saw_slam_drill = False
        for _ in range(120):
            tel, info = train_env.reset()
            if math.isclose(train_env._episode_time_limit_s, 2.0, abs_tol=1e-6):
                saw_slam_drill = True
                ang = float(info["body_angle_deg"])
                om = float(info["omega_deg_s"])
                lin_spd = math.hypot(*train_env.sim.chassis.linearVelocity)
                assert 42.0 <= ang <= 62.0
                assert -340.0 <= om <= -180.0
                assert 8.0 <= lin_spd <= 11.5
                assert float(tel[2]) <= -0.95  # primed negative angular velocity in telemetry
                assert not bool(info["terminated"])
                break
        assert saw_slam_drill, f"expected high-angle nose-slam drill spawn in {drill_mode}"
