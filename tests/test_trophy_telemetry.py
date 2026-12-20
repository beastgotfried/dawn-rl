import numpy as np
import pytest

from dawn_rl.telemetry import DrivingTelemetryTracker, TELEMETRY_V10_DIM, TELEMETRY_V10_FEATURE_NAMES


def frame(t, **changes):
    info = dict(observation_captured_at=t, distance_m=10.0, body_angle_deg=10.0,
                ground_valid=True, front_clearance_radii=0.0, rear_clearance_radii=0.0,
                min_wheel_clearance_radii=0.0, terrain_slope_under_deg=4.0,
                terrain_slope_ahead_deg=8.0, pitch_vs_terrain_deg=6.0)
    return {**info, **changes}


def features(vector):
    assert vector.dtype == np.float32 and np.isfinite(vector).all()
    return dict(zip(TELEMETRY_V10_FEATURE_NAMES, vector, strict=True))


def test_trophy_distinguishes_contact_from_a_missing_wheel_and_never_holds_invalid_pose():
    tracker = DrivingTelemetryTracker(dim=TELEMETRY_V10_DIM)
    contact = features(tracker.reset(frame(1.0)))
    assert contact['front_wheel_valid'] == contact['rear_wheel_valid'] == 1
    assert contact['front_wheel_clearance'] == 0
    partial = features(tracker.update(1, frame(1.1, front_clearance_radii=None,
                                               single_wheel_contact=True, terrain_slope_ahead_deg=None)))
    assert partial['rear_wheel_valid'] == 1
    assert partial['front_wheel_valid'] == partial['single_wheel_contact'] == partial['slope_ahead_valid'] == 0
    missing = features(tracker.update(2, frame(1.2, body_angle_deg=None, ground_valid=False)))
    for key in ('ground_valid', 'pose_valid', 'pose_sin', 'pose_cos', 'front_wheel_valid', 'rear_wheel_valid',
                'angular_velocity', 'angular_velocity_ema', 'terrain_slope_under', 'slope_under_valid'):
        assert missing[key] == 0, key
    restored = features(tracker.update(1, frame(1.3, body_angle_deg=55)))
    assert restored['angular_velocity'] == restored['landing_pitch_valid'] == 0


def test_trophy_trailing_speed_and_pedal_duration_use_only_measured_intervals():
    tracker = DrivingTelemetryTracker(dim=TELEMETRY_V10_DIM)
    tracker.reset(frame(0.0))
    tracker.update(2, frame(.1, distance_m=9))
    reverse = features(tracker.update(2, frame(.2, distance_m=9)))
    assert reverse['approach_speed'] == pytest.approx(-5 / 20)
    assert reverse['approach_speed_valid'] == 1
    assert reverse['held_action_seconds'] == pytest.approx(.2 / 2)
    gap = features(tracker.update(1, frame(.3, reward_deferred=True, distance_m=None)))
    assert gap['no_progress_seconds'] == gap['approach_speed_valid'] == gap['forward_speed_ema'] == 0
    assert gap['held_action_seconds'] == pytest.approx(.1 / 2)
    after = features(tracker.update(1, frame(.4, distance_m=9)))
    assert after['forward_speed'] == after['approach_speed_valid'] == after['no_progress_seconds'] == 0
    assert features(tracker.update(1, frame(.5, distance_m=9)))['no_progress_seconds'] == pytest.approx(.1 / 5)


def test_landing_pitch_uses_a_bounded_descent_and_abstains_on_missing_evidence():
    tracker = DrivingTelemetryTracker(dim=TELEMETRY_V10_DIM)
    tracker.reset(frame(1.0, body_angle_deg=8))
    descent = dict(airborne=True, min_wheel_clearance_radii=1.0, front_clearance_radii=1.0,
                   rear_clearance_radii=1.1, clearance_rate_radii_s=-5.0)
    landing = features(tracker.update(0, frame(1.1, **descent)))
    assert landing['landing_pitch_valid'] == 1
    assert landing['landing_pitch_error'] == pytest.approx((10 + 20 * .2 - 8) / 45)
    for t, change in [(1.2, {'clearance_rate_radii_s': 5}), (1.3, {'terrain_slope_ahead_deg': None}),
                      (1.4, {'rear_clearance_radii': None}), (1.5, {'clearance_rate_radii_s': float('nan')})]:
        obs = features(tracker.update(1, frame(t, **{**descent, **change})))
        assert obs['landing_pitch_valid'] == obs['landing_pitch_error'] == 0
