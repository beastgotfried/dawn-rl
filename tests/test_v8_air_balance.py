"""Tests for v8 air-balance, takeoff/mid-air/landing shaping, and 16->24 telemetry widening."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from dawn_rl import pose_vision
from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
from dawn_rl.live_cli import check_configuration, read_configuration
from dawn_rl.live_training import CollectionError, _audit_visual_reward
from dawn_rl.ppo import PPOConfig, PPOTrainer, RolloutBatch
from dawn_rl.telemetry import DrivingTelemetryTracker, TELEMETRY_DIM, TELEMETRY_V8_DIM
from dawn_rl.visual_reward import AirBalanceTracker, VisualRewardConfig, VisualRewardShaper


def _ground(
    *,
    rear: float = 0.1,
    front: float = 0.1,
    slope_under: float | None = 0.0,
    slope_ahead: float | None = 0.0,
    airborne: bool | None = None,
    single_wheel: bool | None = None,
) -> dict:
    min_c = min(rear, front)
    max_c = max(rear, front)
    return {
        "ground_valid": True,
        "rear_clearance_radii": rear,
        "front_clearance_radii": front,
        "min_wheel_clearance_radii": min_c,
        "max_wheel_clearance_radii": max_c,
        "airborne": (min_c >= 0.65) if airborne is None else airborne,
        "single_wheel_contact": (min_c <= 0.55 and max_c >= 1.15) if single_wheel is None else single_wheel,
        "terrain_slope_under_deg": slope_under,
        "terrain_slope_ahead_deg": slope_ahead,
        "valid_terrain_fraction": 0.9,
    }


def _v8_visual_config(**overrides) -> VisualRewardConfig:
    base = dict(
        topple_detector_version=3,
        topple_eligibility_version=2,
        topple_cost_per_second=1.0,
        topple_tilt_degrees=55.0,
        topple_min_rotation_degrees=12.0,
        topple_incident_cap=2.5,
        topple_episode_cap=5.0,
        air_balance_cost_per_second=0.85,
        air_balance_deadband_deg=22.0,
        air_balance_scale_deg=55.0,
        air_balance_episode_cap=6.0,
        landing_impact_cost_scale=1.5,
        landing_deadband_deg=22.0,
        landing_scale_deg=45.0,
        landing_min_air_seconds=0.2,
    )
    base.update(overrides)
    return VisualRewardConfig(**base)


def test_grounded_steep_hill_climbing_incurs_zero_air_balance_penalty():
    tracker = AirBalanceTracker(_v8_visual_config())
    # Both wheels planted on a +45 deg steep hill: zero penalty!
    for i in range(6):
        res = tracker.observe(
            46.0,
            _ground(rear=0.1, front=0.1, slope_under=45.0, slope_ahead=42.0),
            1.0 + i * 0.1,
            contiguous=(i > 0),
            eligible=True,
        )
        assert res["reward_air_balance"] == 0.0
        assert res["air_balance_phase"] == "grounded"
        assert res["airborne"] is False


def test_air_balance_distinguishes_outgoing_midair_corrective_spin_and_incoming():
    cfg = _v8_visual_config()

    # Case A: Outgoing into air and nose-diving FURTHER nose-down (outward spin).
    t_outward = AirBalanceTracker(cfg)
    t_outward.observe(-30.0, _ground(rear=0.2, front=0.2, slope_under=-10.0, slope_ahead=10.0), 1.0, contiguous=False, eligible=True)
    r_launch = t_outward.observe(-40.0, _ground(rear=1.0, front=1.2, slope_under=-10.0, slope_ahead=10.0), 1.1, contiguous=True, eligible=True)
    assert r_launch["air_balance_phase"] == "outgoing"
    assert r_launch["reward_air_balance"] < 0.0

    # Mid-air descending (incoming) while STILL spinning further nose-down (-40 -> -52 deg):
    r_inc_bad = t_outward.observe(-52.0, _ground(rear=0.7, front=0.8, slope_under=10.0, slope_ahead=15.0), 1.2, contiguous=True, eligible=True)
    assert r_inc_bad["air_balance_phase"] == "incoming"

    # Case B: Identical incoming attitude (-52 deg) EXCEPT actively correcting nose UP (-64 -> -52 deg, inward spin):
    t_inward = AirBalanceTracker(cfg)
    t_inward.observe(-55.0, _ground(rear=0.2, front=0.2, slope_under=-10.0, slope_ahead=10.0), 1.0, contiguous=False, eligible=True)
    t_inward.observe(-64.0, _ground(rear=1.0, front=1.2, slope_under=-10.0, slope_ahead=10.0), 1.1, contiguous=True, eligible=True)
    r_inc_good = t_inward.observe(-52.0, _ground(rear=0.7, front=0.8, slope_under=10.0, slope_ahead=15.0), 1.2, contiguous=True, eligible=True)
    assert r_inc_good["air_balance_phase"] == "incoming"
    # Outward spin penalty (2.0x) must be > 5x larger than corrective inward spin (0.35x).
    assert (-r_inc_bad["reward_air_balance"]) > 5.0 * (-r_inc_good["reward_air_balance"])


def test_touchdown_penalizes_crooked_landing_and_spares_clean_landing():
    cfg = _v8_visual_config(air_balance_cost_per_second=0.0, landing_impact_cost_scale=1.5)

    # Clean landing: airborne 0.3s, aligned within 5 deg of landing slope -> 0 penalty.
    clean = AirBalanceTracker(cfg)
    for i, (clr, ang) in enumerate([(0.1, 0.0), (1.2, 8.0), (1.8, 12.0), (1.1, 14.0), (0.8, 16.0), (0.15, 17.0)]):
        res = clean.observe(ang, _ground(rear=clr, front=clr, slope_under=15.0, slope_ahead=15.0), 10.0 + i * 0.1, contiguous=(i > 0), eligible=True)
    assert res["air_balance_phase"] == "touchdown"
    assert res["air_balance_touchdown_penalty"] == 0.0
    assert res["reward_air_balance"] == 0.0

    # Crooked nose-first landing: airborne 0.3s, slams at -30 deg into +20 deg upslope (50 deg error!).
    crooked = AirBalanceTracker(cfg)
    for i, (clr, ang) in enumerate([(0.1, 0.0), (1.2, -10.0), (1.8, -25.0), (1.1, -35.0), (0.8, -32.0), (0.15, -30.0)]):
        res = crooked.observe(ang, _ground(rear=clr, front=clr, slope_under=20.0, slope_ahead=20.0), 10.0 + i * 0.1, contiguous=(i > 0), eligible=True)
    assert res["air_balance_phase"] == "touchdown"
    assert res["air_balance_touchdown_error_deg"] >= 50.0 - 1e-6
    assert res["air_balance_touchdown_penalty"] > 0.8
    assert math.isclose(res["reward_air_balance"], -res["air_balance_touchdown_penalty"], abs_tol=1e-9)


def test_air_balance_episode_cap_and_gap_break():
    cfg = _v8_visual_config(air_balance_cost_per_second=5.0, air_balance_episode_cap=0.4)
    tracker = AirBalanceTracker(cfg)
    total = 0.0
    for i in range(10):
        # Introduce a gap at i=5; cap must NOT reset across gaps.
        t = 1.0 + i * 0.1 + (2.0 if i >= 5 else 0.0)
        res = tracker.observe(-70.0, _ground(rear=2.0, front=2.0, slope_under=10.0, slope_ahead=10.0), t, contiguous=(i > 0 and i != 5), eligible=True)
        total += -res["reward_air_balance"]
    assert math.isclose(total, 0.4, abs_tol=1e-9)
    assert math.isclose(tracker.episode_paid, 0.4, abs_tol=1e-9)


def test_telemetry_v8_24dim_and_lossless_16_to_24_checkpoint_widening(tmp_path):
    tracker = DrivingTelemetryTracker(dim=TELEMETRY_V8_DIM)
    v0 = tracker.reset({
        "distance_m": 10.0, "body_angle_deg": 12.0, "fuel_fraction": 0.8,
        "observation_captured_at": 1.0, "ground_valid": True, "airborne": True,
        "min_wheel_clearance_radii": 2.0, "clearance_rate_radii_s": -5.0,
        "air_time_seconds": 0.4, "terrain_slope_under_deg": 15.0,
        "terrain_slope_ahead_deg": 22.5, "pitch_vs_terrain_deg": -9.0,
    })
    assert v0.shape == (TELEMETRY_V8_DIM,) and v0.dtype == np.float32
    assert v0[16] == 1.0  # airborne_flag
    assert math.isclose(float(v0[17]), 2.0 / 4.0, rel_tol=1e-4)  # min_wheel_clearance
    assert v0[18] == 0.0  # clearance_rate is 0 on initial reset frame
    assert math.isclose(float(v0[21]), 22.5 / 45.0, rel_tol=1e-4)  # terrain_slope_ahead
    assert v0[23] == 1.0  # ground_valid

    # Train a 16-dim v7 checkpoint for 1 update so Adam moments exist on all tensors.
    cfg16 = HudPolicyConfig(
        frame_stack=4, image_height=36, image_width=80, depths=(8, 8, 8),
        embedding_dim=32, hidden_dim=24, fuel_height=8, fuel_width=16,
        rpm_height=16, rpm_width=16, hud_embedding_dim=8,
        telemetry_dim=TELEMETRY_DIM, telemetry_hidden_dim=16,
    )
    model16 = HudImpalaActorCritic(cfg16)
    trainer16 = PPOTrainer(model16, PPOConfig(epochs=1, minibatch_size=4, target_kl=None))
    obs16 = {
        "screen": torch.randint(0, 256, (8, 12, 36, 80), dtype=torch.uint8),
        "fuel": torch.randint(0, 256, (8, 3, 8, 16), dtype=torch.uint8),
        "rpm": torch.randint(0, 256, (8, 3, 16, 16), dtype=torch.uint8),
        "telemetry": torch.randn((8, TELEMETRY_DIM), dtype=torch.float32),
    }
    with torch.inference_mode():
        actions, log_probs, _, values = model16.get_action_and_value(obs16)
    trainer16.update(RolloutBatch(
        observations=obs16, actions=actions, rewards=torch.ones(8), values=values,
        old_log_probs=log_probs, next_values=torch.zeros(8),
        terminated=torch.tensor([False] * 7 + [True]), truncated=torch.zeros(8, dtype=torch.bool),
        policy_version=0,
    ))
    ckpt16 = trainer16.save_checkpoint(tmp_path / "v7_16.pt")

    # Widen 16 -> 24 losslessly: step-0 predictions must be BIT-EXACT regardless of the 8 new features!
    trainer24 = PPOTrainer.upgrade_checkpoint_for_telemetry(
        ckpt16, telemetry_dim=TELEMETRY_V8_DIM, telemetry_hidden_dim=16,
    )
    assert trainer24.model.config.telemetry_dim == TELEMETRY_V8_DIM
    extra8 = torch.randn((8, TELEMETRY_V8_DIM - TELEMETRY_DIM), dtype=torch.float32) * 10.0
    obs24 = {**obs16, "telemetry": torch.cat([obs16["telemetry"], extra8], dim=-1)}
    with torch.inference_mode():
        l16, v16 = trainer16.model(obs16)
        l24, v24 = trainer24.model(obs24)
    assert torch.equal(l16, l24)
    assert torch.equal(v16, v24)

    # Save & reload widened checkpoint to verify strict Adam moment validation passes.
    ckpt24 = trainer24.save_checkpoint(tmp_path / "v8_24.pt")
    reloaded = PPOTrainer.load_checkpoint(ckpt24)
    assert reloaded.model.config.telemetry_dim == TELEMETRY_V8_DIM


def test_v8_config_and_visual_shaper_audit():
    payload = read_configuration(Path("configs/hcr-live-10hz-visual-v8-balance.json"))
    report = check_configuration(payload)
    assert report["configuration_complete"] is True
    assert payload["model"]["telemetry_dim"] == TELEMETRY_V8_DIM
    assert payload["reward"]["terminal_penalty"] == -20.0

    cfg = VisualRewardConfig(**payload["visual_reward"])

    class _NoRefuels:
        def reset(self): pass
        def update(self, *a, **k): return None

    state = {"angle": -35.0, "ground": _ground(rear=0.2, front=0.2, slope_under=0.0, slope_ahead=15.0)}
    shaper = VisualRewardShaper(
        cfg,
        fuel_estimator=lambda *a, **k: {"accepted": True, "fill_fraction": 0.7},
        pose_estimator=lambda *a, **k: {"pose_accepted": True, "body_angle_deg": state["angle"], "ground": state["ground"]},
        refuel_tracker=_NoRefuels(),
    )
    steps = [
        (-25.0, _ground(rear=0.2, front=0.2, slope_under=0.0, slope_ahead=15.0), 100.0, False),
        (-40.0, _ground(rear=1.5, front=1.6, slope_under=0.0, slope_ahead=15.0), 101.0, False),
        (-55.0, _ground(rear=1.1, front=1.2, slope_under=10.0, slope_ahead=18.0), None, True),  # deferred distance posture-only!
        (-48.0, _ground(rear=0.1, front=0.1, slope_under=18.0, slope_ahead=18.0), 104.0, False),
    ]
    paid_air = 0.0
    for i, (ang, grd, dist, deferred) in enumerate(steps):
        state["angle"] = ang
        state["ground"] = grd
        extra = shaper.observe(
            object(), state="gameplay", timestamp=10.0 + i * 0.1, sequence_id=10 + i,
            episode_id=1, stream_epoch=1, generation=1, invalidations=0,
            distance_m=dist, progress_deferred=deferred, state_confident=True,
        )
        info = {
            **shaper.last_info,
            "reward_progress": 0.0,
            "reward_terminal": 0.0,
            "distance_m": dist,
            "reward_deferred": deferred,
            "terminated": False,
            "game_state": "gameplay",
            "stream_epoch": 1,
            "observation_generation": 1,
            "history_invalidations": 0,
            "source_sequence_id": 10 + i,
            "observation_captured_at": 10.0 + i * 0.1,
        }
        audit = {}
        _audit_visual_reward(audit, info, extra, expected_config=cfg)
        paid_air += -audit["reward_air_balance"]
    assert paid_air > 0.0

    # Forged positive air balance reward must fail audit.
    with pytest.raises(CollectionError):
        _audit_visual_reward({}, {**info, "reward_air_balance": 0.1}, extra + 0.1, expected_config=cfg)


def test_estimate_ground_on_real_eval_images_and_blank_frame():
    # Blank frame must never fabricate ground.
    blank = np.zeros((540, 1200, 3), dtype=np.uint8)
    fake_pose = {
        "pose_accepted": True, "body_angle_deg": 0.0,
        "body_component": {"center": [250.0, 250.0], "bbox": [200, 220, 300, 280]},
        "wheel_centers": [
            {"identity": "rear", "center": [210.0, 280.0], "radius_px": 15.0},
            {"identity": "front", "center": [290.0, 280.0], "radius_px": 15.0},
        ],
    }
    blank_g = pose_vision.estimate_ground(blank, fake_pose)
    assert blank_g is not None and blank_g["ground_valid"] is False

    eval_dir = Path("artifacts/vision-prototype-v2-20261122/evaluation-inputs")
    if not (eval_dir / "v2-06.png").is_file():
        pytest.skip("evaluation input fixtures not present")

    def _run(name: str):
        im = Image.open(eval_dir / name).convert("RGB")
        if im.size == (2400, 1080):
            im = im.resize((1200, 540), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.uint8)
        return pose_vision.estimate(arr, known_gameplay=True)

    p6 = _run("v2-06.png")
    assert p6["pose_accepted"] and p6["ground"]["ground_valid"]
    assert p6["ground"]["airborne"] is False and p6["ground"]["single_wheel_contact"] is False
    assert abs(p6["body_angle_deg"] - p6["ground"]["terrain_slope_under_deg"]) < 6.0

    p7 = _run("v2-07.png")  # wooden bridge
    assert p7["pose_accepted"] and p7["ground"]["ground_valid"]
    assert p7["ground"]["airborne"] is False and p7["ground"]["single_wheel_contact"] is True

    p8 = _run("v2-08.png")  # steep valley wheelie + overlay
    assert p8["pose_accepted"] and p8["ground"]["ground_valid"]
    assert p8["ground"]["single_wheel_contact"] is True
    assert p8["ground"]["terrain_slope_under_deg"] < -10.0

    p9 = _run("v2-09.png")  # launch / airborne wheelie
    assert p9["pose_accepted"] and p9["ground"]["ground_valid"]
    assert p9["ground"]["airborne"] is True


def test_air_balance_aligned_steep_climb_and_negative_clearance_guards():
    """Planted steep climb aligned with terrain must not incur wheel-lift GAS penalty; <-0.5 clearance clamps to 0."""
    cfg = VisualRewardConfig(
        wheel_lift_throttle_cost_per_second=1.2,
        wheel_lift_clearance_deadband_radii=1.15,
        wheel_lift_clearance_scale_radii=0.65,
    )
    tracker = AirBalanceTracker(cfg)
    # Seed previous sample so dt > 0
    g_base = {
        "ground_valid": True,
        "rear_clearance_radii": 0.1,
        "front_clearance_radii": 0.1,
        "min_wheel_clearance_radii": 0.1,
        "max_wheel_clearance_radii": 0.1,
        "airborne": False,
        "single_wheel_contact": False,
        "terrain_slope_under_deg": 34.0,
        "terrain_slope_ahead_deg": 38.0,
    }
    tracker.observe(timestamp=1.0, angle=36.0, ground=g_base, action=1, eligible=True, contiguous=True)
    # Aligned steep climb (angle=38, s_under=34 => pitch_err=+4 < 12) with big-tire suspension stretch front_c=1.4:
    # must NOT incur wheel_lift_throttle_penalty.
    g_climb = dict(g_base, rear_clearance_radii=-1.8, front_clearance_radii=1.4, min_wheel_clearance_radii=-1.8)
    out_aligned = tracker.observe(timestamp=1.05, angle=38.0, ground=g_climb, action=1, eligible=True, contiguous=True)
    assert out_aligned["wheel_lift_throttle_penalty"] == 0.0
    # True wheelie on the same steep slope (angle=54, s_under=34 => pitch_err=+20 >= 12) MUST still incur penalty.
    out_wheelie = tracker.observe(timestamp=1.10, angle=54.0, ground=g_climb, action=1, eligible=True, contiguous=True)
    assert out_wheelie["wheel_lift_throttle_penalty"] > 0.0


def test_big_tire_extended_wheel_search_radius_and_shared_guard():
    """Cyan garage car big-tire wheel search reaches 0.245 * body_length and estimate_ground shares verified outer radius."""
    assert max(pose_vision._CYAN_RADIUS_FACTORS) >= 0.24
    assert max(pose_vision._CYAN_NORMAL_OFFSETS) >= 0.37
    # Synthetic sky + bright green grass band + brown soil with symmetric cyan big wheels where
    # rear matched inner hub (r=18) and front matched outer tire (r=32, score=0.92).
    rgb = np.zeros((540, 1200, 3), dtype=np.uint8)
    rgb[:312, :, :] = (135, 195, 240)
    rgb[312:328, :, :] = (65, 185, 50)
    rgb[328:, :, :] = (135, 92, 54)
    pose = {
        "pose_accepted": True,
        "body_angle_deg": 0.0,
        "body_component": {"center": [270.0, 240.0], "bbox": [200, 215, 340, 265]},
        "wheel_centers": [
            {"identity": "rear", "center": [215.0, 280.0], "radius_px": 18.0, "score": 0.70},
            {"identity": "front", "center": [325.0, 280.0], "radius_px": 32.0, "score": 0.92},
        ],
    }
    g = pose_vision.estimate_ground(rgb, pose)
    assert g is not None and g["ground_valid"] is True
    assert abs(g["front_clearance_radii"]) < 0.2
    assert abs(g["rear_clearance_radii"]) < 0.2
    assert g["single_wheel_contact"] is False
