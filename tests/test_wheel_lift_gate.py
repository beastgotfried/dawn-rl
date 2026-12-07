"""Tests for v9 wheel-lift telemetry (27-dim) and wheel-lift throttle gate."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from dawn_rl.fast_inference import NativeBnnsPolicyRunner
from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
from dawn_rl.live_training import _audit_visual_reward
from dawn_rl import native_fast
from dawn_rl.ppo import PPOConfig, PPOTrainer
from dawn_rl.telemetry import (
    DrivingTelemetryTracker,
    TELEMETRY_V8_DIM,
    TELEMETRY_V9_DIM,
    TELEMETRY_V9_FEATURE_NAMES,
)
from dawn_rl.visual_reward import AirBalanceTracker, VisualRewardConfig


def test_telemetry_v9_exposes_wheel_clearances_and_single_wheel_contact():
    assert TELEMETRY_V9_DIM == 27
    assert TELEMETRY_V9_FEATURE_NAMES[-3:] == (
        "front_wheel_clearance",
        "rear_wheel_clearance",
        "single_wheel_contact",
    )
    tracker = DrivingTelemetryTracker(dim=TELEMETRY_V9_DIM)
    vec = tracker.reset({
        "observation_captured_at": 1.0,
        "body_angle_deg": 18.0,
        "fuel_fraction": 0.9,
        "distance_m": 10.0,
        "ground_valid": True,
        "airborne": False,
        "single_wheel_contact": True,
        "front_clearance_radii": 2.4,
        "rear_clearance_radii": 0.2,
        "min_wheel_clearance_radii": 0.2,
        "terrain_slope_under_deg": 5.0,
        "terrain_slope_ahead_deg": 10.0,
        "pitch_vs_terrain_deg": 13.0,
    })
    assert vec.shape == (27,)
    assert np.isclose(vec[24], 2.4 / 4.0)
    assert np.isclose(vec[25], 0.2 / 4.0)
    assert vec[26] == 1.0

    # Transient 1-3 tick ground dropouts hold the wheel-lift channels; tick 4 zeros them.
    for tick in range(1, 4):
        vec_hold = tracker.update(0, {
            "outcome_observation_captured_at": 1.0 + 0.05 * tick,
            "ground_valid": False,
        })
        assert vec_hold[23] == 1.0
        assert np.isclose(vec_hold[24], 2.4 / 4.0)
        assert np.isclose(vec_hold[25], 0.2 / 4.0)
        assert vec_hold[26] == 1.0

    vec_expired = tracker.update(0, {"outcome_observation_captured_at": 1.20, "ground_valid": False})
    assert vec_expired[23] == 0.0
    assert vec_expired[24] == 0.0
    assert vec_expired[25] == 0.0
    assert vec_expired[26] == 0.0


def test_telemetry_3_tick_pose_and_ground_dropout_holdover_and_expiry():
    tracker = DrivingTelemetryTracker(dim=TELEMETRY_V9_DIM)
    # Dropouts before any valid pose/ground sample never invent valid state.
    v_init = tracker.reset({"observation_captured_at": 1.0, "body_angle_deg": None, "ground_valid": False})
    assert v_init[4] == 0.0
    assert v_init[23] == 0.0
    v_still_empty = tracker.update(0, {"outcome_observation_captured_at": 1.05, "body_angle_deg": None, "ground_valid": False})
    assert v_still_empty[4] == 0.0
    assert v_still_empty[23] == 0.0

    # Feed two valid samples at 20 Hz to establish non-zero angular_velocity and clearance_rate.
    tracker.update(1, {
        "outcome_observation_captured_at": 1.10,
        "body_angle_deg": 20.0,
        "fuel_fraction": 0.85,
        "distance_m": 25.0,
        "ground_valid": True,
        "airborne": False,
        "single_wheel_contact": True,
        "min_wheel_clearance_radii": 0.4,
        "clearance_rate_radii_s": 0.0,
        "air_time_seconds": 0.0,
        "terrain_slope_under_deg": 22.5,
        "terrain_slope_ahead_deg": -22.5,
        "pitch_vs_terrain_deg": 18.0,
        "front_clearance_radii": 2.0,
        "rear_clearance_radii": 0.4,
    })
    v_valid = tracker.update(1, {
        "outcome_observation_captured_at": 1.15,
        "body_angle_deg": 29.0,  # +9 deg in 0.05s = +180 deg/s => ang_vel = 1.0
        "fuel_fraction": 0.84,
        "distance_m": 25.5,
        "ground_valid": True,
        "airborne": True,
        "single_wheel_contact": False,
        "min_wheel_clearance_radii": 1.2,
        "clearance_rate_radii_s": -4.0,  # => -0.4
        "air_time_seconds": 0.6,
        "terrain_slope_under_deg": 27.0,
        "terrain_slope_ahead_deg": -27.0,
        "pitch_vs_terrain_deg": 22.5,
        "front_clearance_radii": 2.8,
        "rear_clearance_radii": 1.2,
    })
    assert v_valid[4] == 1.0
    assert np.isclose(v_valid[2], 1.0, atol=1e-5)
    assert v_valid[23] == 1.0
    assert np.isclose(v_valid[18], -0.4, atol=1e-5)

    # Ticks 1, 2, 3 of consecutive dropout hold pose & ground values and decay rates by 0.5x/tick.
    for tick in (1, 2, 3):
        v_drop = tracker.update(0, {
            "outcome_observation_captured_at": 1.15 + 0.05 * tick,
            "body_angle_deg": None,
            "ground_valid": False,
        })
        decay = 0.5 ** tick
        assert np.isclose(v_drop[0], v_valid[0], atol=1e-6)
        assert np.isclose(v_drop[1], v_valid[1], atol=1e-6)
        assert np.isclose(v_drop[2], 1.0 * decay, atol=1e-5)
        assert v_drop[4] == 1.0
        assert v_drop[16] == v_valid[16]
        assert np.isclose(v_drop[17], v_valid[17], atol=1e-6)
        assert np.isclose(v_drop[18], -0.4 * decay, atol=1e-5)
        assert np.isclose(v_drop[19], v_valid[19], atol=1e-6)
        assert np.isclose(v_drop[20], v_valid[20], atol=1e-6)
        assert np.isclose(v_drop[21], v_valid[21], atol=1e-6)
        assert np.isclose(v_drop[22], v_valid[22], atol=1e-6)
        assert v_drop[23] == 1.0
        assert np.isclose(v_drop[24], v_valid[24], atol=1e-6)
        assert np.isclose(v_drop[25], v_valid[25], atol=1e-6)
        assert v_drop[26] == v_valid[26]

    # Tick 4 expires holdover and clears validity and ground channels.
    v_exp = tracker.update(0, {
        "outcome_observation_captured_at": 1.35,
        "body_angle_deg": None,
        "ground_valid": False,
    })
    assert v_exp[4] == 0.0
    assert v_exp[2] == 0.0
    assert v_exp[23] == 0.0
    assert np.all(v_exp[16:27] == 0.0)

    # A new valid reading resets dropout counters cleanly.
    v_rec = tracker.update(1, {
        "outcome_observation_captured_at": 1.40,
        "body_angle_deg": 15.0,
        "ground_valid": True,
        "terrain_slope_under_deg": 18.0,
        "front_clearance_radii": 1.6,
        "rear_clearance_radii": 0.4,
        "single_wheel_contact": True,
    })
    assert v_rec[4] == 1.0 and v_rec[23] == 1.0
    v_rec_drop = tracker.update(1, {
        "outcome_observation_captured_at": 1.45,
        "body_angle_deg": None,
        "ground_valid": False,
    })
    assert v_rec_drop[4] == 1.0 and v_rec_drop[23] == 1.0
    assert np.isclose(v_rec_drop[20], 18.0 / 45.0, atol=1e-5)
    assert np.isclose(v_rec_drop[24], 1.6 / 4.0, atol=1e-5)


def test_wheel_lift_throttle_gate_penalizes_pitch_amplifying_pedal_at_low_angle():
    cfg = VisualRewardConfig(
        air_balance_cost_per_second=0.45,
        air_balance_deadband_deg=25.0,
        wheel_lift_throttle_cost_per_second=0.80,
        wheel_lift_clearance_deadband_radii=1.15,
        wheel_lift_clearance_scale_radii=2.5,
    )
    tracker = AirBalanceTracker(cfg)
    # Grounded baseline frame at t=1.0
    g_flat = {
        "ground_valid": True,
        "airborne": False,
        "single_wheel_contact": False,
        "front_clearance_radii": 0.2,
        "rear_clearance_radii": 0.2,
        "min_wheel_clearance_radii": 0.2,
        "terrain_slope_under_deg": 0.0,
        "terrain_slope_ahead_deg": 0.0,
    }
    tracker.observe(9.0, g_flat, 1.0, contiguous=True, eligible=True, action=1)

    # Low-angle (12 deg, ang_vel=60 deg/s, well below air_balance deadband/spin and 55 deg topple)
    # front-wheel lift: GAS (1) is penalized, COAST (0) and BRAKE (2) pay 0.0.
    g_wheelie = {
        **g_flat,
        "single_wheel_contact": True,
        "front_clearance_radii": 2.40,  # excess = (2.40 - 1.15) / 2.5 = 0.50
        "rear_clearance_radii": 0.20,
    }
    info_gas = tracker.observe(12.0, g_wheelie, 1.05, contiguous=True, eligible=True, action=1)
    assert np.isclose(info_gas["wheel_lift_throttle_penalty"], 0.05 * 0.80 * 0.50, atol=1e-6)
    assert np.isclose(info_gas["reward_air_balance"], -info_gas["wheel_lift_throttle_penalty"], atol=1e-6)

    info_coast = tracker.observe(12.0, g_wheelie, 1.10, contiguous=True, eligible=True, action=0)
    assert info_coast["wheel_lift_throttle_penalty"] == 0.0
    assert info_coast["reward_air_balance"] == 0.0

    info_brake = tracker.observe(12.0, g_wheelie, 1.15, contiguous=True, eligible=True, action=2)
    assert info_brake["wheel_lift_throttle_penalty"] == 0.0
    assert info_brake["reward_air_balance"] == 0.0

    # Symmetric rear-wheel lift (nose-dive onset): BRAKE (2) penalized, COAST (0) and GAS (1) pay 0.0.
    g_endo = {
        **g_flat,
        "single_wheel_contact": True,
        "front_clearance_radii": 0.20,
        "rear_clearance_radii": 3.65,  # excess = 1.0
    }
    info_endo_brake = tracker.observe(-12.0, g_endo, 1.20, contiguous=True, eligible=True, action=2)
    assert np.isclose(info_endo_brake["wheel_lift_throttle_penalty"], 0.05 * 0.80 * 1.0, atol=1e-6)

    info_endo_coast = tracker.observe(-12.0, g_endo, 1.25, contiguous=True, eligible=True, action=0)
    assert info_endo_coast["wheel_lift_throttle_penalty"] == 0.0

    # Downhill crest drop (low body pitch + steep negative slope): ground drops
    # away under the front wheel, so GAS must NOT be penalized as a wheelie.
    g_crest_drop = {
        **g_flat,
        "single_wheel_contact": True,
        "front_clearance_radii": 2.40,
        "rear_clearance_radii": 0.20,
        "terrain_slope_under_deg": -18.0,
        "terrain_slope_ahead_deg": -24.0,
    }
    info_crest_gas = tracker.observe(6.0, g_crest_drop, 1.30, contiguous=True, eligible=True, action=1)
    assert info_crest_gas["wheel_lift_throttle_penalty"] == 0.0

    # Audit accounting invariant must hold.
    audit = {}
    full_info = {
        **info_endo_brake,
        "reward_progress": 0.1,
        "reward_terminal": 0.0,
        "reward_refuel": 0.0,
        "reward_stall": 0.0,
        "reward_topple_risk": 0.0,
        "topple_eligibility_version": 1,
        "topple_detector_version": 1,
        "topple_risk_confirmed": False,
        "topple_risk_persisting": False,
        "refuel_detected": False,
        "body_angle_deg": -12.0,
    }
    _audit_visual_reward(audit, full_info, 0.1 + info_endo_brake["reward_air_balance"])
    assert np.isclose(audit["wheel_lift_throttle_penalty"], info_endo_brake["wheel_lift_throttle_penalty"])


def test_checkpoint_widens_losslessly_24_to_27_and_matches_bnns(tmp_path):
    torch.manual_seed(17)
    cfg24 = HudPolicyConfig(telemetry_dim=TELEMETRY_V8_DIM, telemetry_hidden_dim=64)
    model24 = HudImpalaActorCritic(cfg24).eval()
    trainer24 = PPOTrainer(model24, PPOConfig(), device="cpu")
    ckpt = tmp_path / "ckpt24.pt"
    trainer24.save_checkpoint(ckpt)

    trainer27 = PPOTrainer.upgrade_checkpoint_for_telemetry(
        ckpt, telemetry_dim=TELEMETRY_V9_DIM, telemetry_hidden_dim=64, device="cpu",
    )
    assert trainer27.model.config.telemetry_dim == 27

    obs24 = {
        "screen": torch.randint(0, 256, (1, 12, 72, 160), dtype=torch.uint8),
        "fuel": torch.randint(0, 256, (1, 3, 16, 96), dtype=torch.uint8),
        "rpm": torch.randint(0, 256, (1, 3, 48, 64), dtype=torch.uint8),
        "telemetry": torch.randn((1, 24), dtype=torch.float32),
    }
    obs27 = {
        **obs24,
        "telemetry": torch.cat([obs24["telemetry"], torch.tensor([[1.2, 0.3, 1.0]], dtype=torch.float32)], dim=1),
    }
    with torch.inference_mode():
        l24, v24 = trainer24.model(obs24)
        l27, v27 = trainer27.model(obs27)
    assert torch.allclose(l24, l27, atol=1e-6)
    assert torch.allclose(v24, v27, atol=1e-6)

    if native_fast.available():
        runner = NativeBnnsPolicyRunner(trainer27.model)
        bnns_obs = {k: v.squeeze(0) for k, v in obs27.items()}
        bl, bv = runner.forward(bnns_obs)
        assert torch.allclose(bl, l27, atol=1e-5)
        assert torch.allclose(bv, v27, atol=1e-5)
