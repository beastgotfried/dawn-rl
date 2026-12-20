"""Independent monitor checks against recorded P2 runtime evidence and forgeries."""
import copy
from dataclasses import asdict
import importlib.util
from pathlib import Path

import pytest

from test_driving_reward_v2 import Harness, _lift_ground

_PATH = Path(__file__).resolve().parents[1] / 'scripts/hcr_monitor/record_monitor_verification.py'
_SPEC = importlib.util.spec_from_file_location('monitor_driving_audit', _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def trace(steps, **config):
    h = Harness(**config)
    rows = []
    for index, step in enumerate(steps):
        step = dict(step)
        ground = step.pop('ground', None)
        if ground is not None:
            h.pose['ground'] = ground
        h.step(**step)
        info = h.info
        row = dict(info, event='transition', rollout_index=0, index=index,
            terminated=info['game_state'] == 'terminal', reward=sum(info.get(k, 0.) for k in _MODULE.AUDIT_COMPONENTS),
            outcome_observation_captured_at=info['observation_captured_at'],
            outcome_source_sequence_id=info['source_sequence_id'], outcome_stream_epoch=h.env._stream_epoch,
            outcome_observation_generation=step.get('generation', 1), outcome_history_invalidations=0,
            executed_action=step.get('action', 1))
        if not index:
            row['reward_baseline'] = dict(distance_m=100., confidence=1., state_confidence=1.,
                captured_at=100., source_sequence_id=800, stream_epoch=h.env._stream_epoch)
        rows.append(row)
    return rows, dict(reward=dict(version=2, distance_scale=.1, terminal_penalty=-5.), visual_reward=asdict(h.cfg))


def verify(rows, cfg):
    report = _MODULE.audit_rewards(rows, cfg)
    assert report['passed'], report
    assert report['fully_verified'], report
    return report['component_audit']


def ground(clearance=0., slope=0.):
    return dict(ground_valid=True, airborne=clearance >= .65, single_wheel_contact=False,
                rear_clearance_radii=clearance, front_clearance_radii=clearance,
                min_wheel_clearance_radii=clearance, terrain_slope_under_deg=slope,
                terrain_slope_ahead_deg=slope)


def test_frontier_reverse_deferred_resume_context_and_terminal():
    rows, cfg = trace([dict(distance=d) for d in (101, 100, 99, 101, 102)] + [
        dict(distance=None, confidence=0.), dict(distance=105), dict(distance=106),
        dict(distance=110, generation=2), dict(distance=111, generation=2),
        dict(distance=112, state='terminal', generation=2)])
    report = verify(rows, cfg)
    assert report['component_totals']['reward_progress'] == pytest.approx(.4)
    assert rows[-1]['progress_new_max_m'] == 0


@pytest.mark.parametrize('angle,action', [(0., 1), (0., 2), (160., 0), (-160., 0)])
def test_replays_stall_caps_and_grounded_recovery(angle, action):
    steps = [dict(angle=angle, action=action)]*12 + [dict(distance=d, action=2) for d in (99, 100, 101, 102, 103)]
    rows, cfg = trace(steps, motion_stall_grace_seconds=.25, inverted_grace_seconds=.25,
                      stall_episode_cap=.03, air_balance_cost_per_second=.1,
                      landing_impact_cost_scale=.15)
    report = verify(rows, cfg)
    assert report['stall_penalty_total'] == pytest.approx(.03)
    assert report['recovery_reward_total'] == pytest.approx(.1)


@pytest.mark.parametrize('field,value', [
    ('driving_no_motion_seconds', 0.), ('driving_stall_charged_seconds', 0.),
    ('driving_distance_delta_m', 1.), ('driving_contiguous', False),
    ('driving_grounded', False), ('driving_action', 0), ('driving_recovery_total', .1),
    ('driving_reward_version', True), ('progress_max_before_m', 90.),
    ('progress_new_max_m', 1.), ('progress_contiguous', False),
    ('reward_stall', 0.), ('reward_recovery', .1), ('reward_air_balance', .1),
])
def test_rejects_forged_reward_and_provenance_even_with_rewritten_sum(field, value):
    rows, cfg = trace([{}]*6, motion_stall_grace_seconds=.25)
    rows[-1][field] = value
    rows[-1]['reward'] = sum(rows[-1].get(k, 0.) for k in _MODULE.AUDIT_COMPONENTS)
    assert not _MODULE.audit_rewards(rows, cfg)['passed']


@pytest.mark.parametrize('field', [*_MODULE.DRIVING_NUMERIC_FIELDS, *_MODULE.DRIVING_BOOL_FIELDS,
    *_MODULE.PROGRESS_FIELDS, 'driving_reward_version', 'reward_recovery', 'driving_stall_reason'])
def test_requires_every_v2_field(field):
    rows, cfg = trace([{}])
    del rows[0][field]
    assert not _MODULE.audit_rewards(rows, cfg)['passed']


@pytest.mark.parametrize('gap', ['distance', 'terrain', 'context'])
def test_air_gap_cannot_create_phantom_landing_or_refund_cap(gap):
    steps = [dict(distance=100+i, angle=-45., ground=ground(1.)) for i in range(4)]
    if gap == 'distance':
        steps.append(dict(distance=None, confidence=0., angle=-45.))
    elif gap == 'terrain':
        g = ground(1.)
        g.update(terrain_slope_under_deg=None, terrain_slope_ahead_deg=None)
        steps.append(dict(distance=104, angle=-45., ground=g))
    else:
        steps.append(dict(distance=104, angle=-45., generation=2))
    steps.append(dict(distance=105, angle=-45., ground=ground(), generation=2 if gap == 'context' else 1))
    rows, cfg = trace(steps, air_balance_cost_per_second=.1, landing_impact_cost_scale=.15,
                      air_balance_episode_cap=.01)
    verify(rows, cfg)
    assert rows[-1]['air_balance_touchdown_penalty'] == 0


def air_trace(**config):
    return trace([dict(distance=100+i, angle=-10.*i, action=0, ground=ground(c))
                  for i, c in enumerate((.1, 1.2, 1.8, 1.1, .8, .15))],
                  air_balance_cost_per_second=.1, landing_impact_cost_scale=.15, **config)


def test_air_cost_and_landing_reconstruct_actual_profile_and_caps():
    rows, cfg = air_trace(air_balance_episode_cap=.07)
    report = verify(rows, cfg)
    assert report['air_balance_penalty_total'] == pytest.approx(.07)
    assert rows[-1]['air_balance_phase'] == 'touchdown'
    assert rows[-1]['air_balance_touchdown_penalty'] > 0


@pytest.mark.parametrize('field,value', [('air_balance_penalty_episode_total', 0.),
    ('air_balance_touchdown_penalty', 0.), ('air_balance_touchdown_error_deg', 0.),
    ('air_balance_phase', 'grounded'), ('air_time_seconds', 2.),
    ('pitch_vs_terrain_deg', 0.), ('clearance_rate_radii_s', 0.), ('reward_air_balance', 0.)])
def test_rejects_forged_air_evidence(field, value):
    rows, cfg = air_trace()
    rows[-1][field] = value
    rows[-1]['reward'] = sum(rows[-1].get(k, 0.) for k in _MODULE.AUDIT_COMPONENTS)
    assert not _MODULE.audit_rewards(rows, cfg)['passed']


def test_late_terminal_preserves_air_cost_but_extension_cannot_pay_it():
    rows, cfg = air_trace()
    before = copy.deepcopy(rows[-1])
    row = rows[-1]
    row.update(late_terminal=True, terminated=True, reward_terminal=-5., reward=row['reward']-5,
        pre_terminal_reward_deferred=False, pre_terminal_visual_reward_evidence=before,
        terminal_extension_components={k: -5. if k == 'reward_terminal' else 0. for k in _MODULE.AUDIT_COMPONENTS})
    verify(rows, cfg)
    row['terminal_extension_components']['reward_air_balance'] = -.01
    row['reward_air_balance'] -= .01
    row['reward'] -= .01
    assert not _MODULE.audit_rewards(rows, cfg)['passed']


def test_pose_v2_ground_requires_both_wheels_or_positive_inverted_roof():
    tracker = _MODULE._DrivingEvidence()
    cfg = dict(_MODULE.VISUAL_DEFAULTS, pose_detector_version=2)
    row = dict(distance_m=100., body_angle_deg=0., outcome_observation_captured_at=1.,
               ground_valid=True, airborne=False, single_wheel_contact=False,
               min_wheel_clearance_radii=0., driving_action=1)
    assert not tracker.update(row, False, cfg, 0.)['driving_grounded']
    row.update(front_clearance_radii=0., rear_clearance_radii=3.)
    assert tracker.update(row, False, cfg, 0.)['driving_grounded']
    row.update(front_clearance_radii=None, rear_clearance_radii=None, roof_contact=True, body_angle_deg=160.)
    assert tracker.update(row, False, cfg, 0.)['driving_grounded']
    row['roof_contact'] = 1
    assert not tracker.update(row, False, cfg, 0.)['driving_grounded']


def test_monitor_replays_accepted_action_and_not_a_claimed_driving_action():
    rows, cfg = trace([{}]*6, motion_stall_grace_seconds=.25)
    for row in rows:
        row['action'] = row.pop('executed_action')
        row['driving_action'] = float(row['driving_action'])
    verify(rows, cfg)
    rows[-1]['action'] = 2
    assert not _MODULE.audit_rewards(rows, cfg)['passed']


def test_pose_v2_partial_wheel_and_roof_do_not_create_flight():
    roof = {**ground(2.7), 'airborne': False, 'roof_contact': True}
    partial = {**ground(1.), 'airborne': False, 'front_clearance_radii': None}
    rows, cfg = trace([dict(angle=178., ground=roof)] * 12 + [dict(ground=partial)],
                      pose_detector_version=2, air_balance_cost_per_second=.1)
    assert verify(rows, cfg)['stall_penalty_total'] > 0


@pytest.mark.parametrize('action,slope,speed,charged', [
    (1, 21., -4., True), (0, 20., -3., True), (2, 20., -4., False),
    (1, -22., -3., False), (1, 20., None, False), (1, 20., -.8, False),
])
def test_rollback_requires_sustained_uncommanded_uphill_motion(monkeypatch, action, slope, speed, charged):
    from dawn_rl.trophy_motion import TrophyMotion
    monkeypatch.setattr(TrophyMotion, 'update', lambda self, pixels, pose, t: speed if t > 100.125 else None)
    rows, cfg = trace([dict(angle=20., ground=ground(slope=slope), action=action)]*8,
                      pose_detector_version=2, uphill_rollback_cost_per_second=.18)
    amount = verify(rows, cfg)['stall_penalty_total']
    assert amount == pytest.approx((.875-.3)*.18 if charged else 0.)
    if charged:
        assert rows[-1]['driving_stall_reason'] == 'uphill_rollback'
        rows[-1]['visual_speed_radii_s'] = 1.
        assert not _MODULE.audit_rewards(rows, cfg)['passed']


def test_stationary_inversion_without_visible_ground_never_claims_contact():
    still = dict(angle=-157., ground={'ground_valid': False}, action=0)
    rows, cfg = trace([still] * 15, stationary_inversion_seconds=1.5, pose_detector_version=2)
    assert all(not row['driving_grounded'] and not row['ground_valid'] for row in rows)
    assert rows[-1]['driving_stall_reason'] == 'stationary_inversion'
    assert verify(rows, cfg)['stall_penalty_total'] == pytest.approx(.25 * .12)
    forged = copy.deepcopy(rows)
    forged[-2]['body_angle_deg'] = -145.
    assert not _MODULE.audit_rewards(forged, cfg)['passed']


@pytest.mark.parametrize('bad', [dict(distance=101), dict(angle=-140.), dict(angle=0.),
                                 dict(distance=None, confidence=0.), dict(generation=2),
                                 dict(ground=ground(2.))])
def test_flight_motion_or_missing_evidence_breaks_stationary_inversion(bad):
    still = dict(angle=-157., ground={'ground_valid': False}, action=1)
    rows, cfg = trace([still] * 10 + [{**still, **bad}] + [still] * 10,
                      stationary_inversion_seconds=1.5, pose_detector_version=2)
    assert verify(rows, cfg)['stall_penalty_total'] == 0
    assert not any(row['driving_recovery_armed'] for row in rows)


def test_independent_audit_imports_no_live_trainer():
    import ast
    tree = ast.parse(_PATH.read_text())
    assert not any(isinstance(n, ast.ImportFrom) and (n.module or '').startswith('dawn_rl') for n in ast.walk(tree))


def test_stable_landing_bonus_uses_verified_air_time_frontier_and_episode_cap():
    cycle = (.1, 1.2, 1.8, 1.1, .8, .15)
    rows, cfg = trace([dict(distance=100+i, angle=0., action=0, ground=ground(c))
                       for i, c in enumerate(cycle*2)],
                      air_balance_cost_per_second=.1, landing_impact_cost_scale=.15,
                      stable_landing_bonus=.05, stable_landing_episode_cap=.075)
    report = verify(rows, cfg)
    assert report['landing_reward_total'] == pytest.approx(.075)
    forged = copy.deepcopy(rows)
    forged[-1]['reward_landing'] = .05
    forged[-1]['landing_bonus_episode_total'] = .1
    forged[-1]['reward'] += .025
    assert not _MODULE.audit_rewards(forged, cfg)['passed']
    forged = copy.deepcopy(rows)
    forged[5]['progress_new_max_m'] = 0.
    assert not _MODULE.audit_rewards(forged, cfg)['passed']


@pytest.mark.parametrize('field', ['reward_air_balance', 'air_balance_phase', 'air_time_seconds',
                                    'driving_grounded', 'progress_max_distance_m'])
def test_late_terminal_cannot_omit_nested_provenance(field):
    rows, cfg = air_trace()
    row = rows[-1]
    before = copy.deepcopy(row)
    row.update(late_terminal=True, terminated=True, reward_terminal=-5., reward=row['reward']-5,
        pre_terminal_reward_deferred=False, pre_terminal_visual_reward_evidence=before,
        terminal_extension_components={k: -5. if k == 'reward_terminal' else 0. for k in _MODULE.AUDIT_COMPONENTS})
    del before[field]
    assert not _MODULE.audit_rewards(rows, cfg)['passed']


@pytest.mark.parametrize('field,value', [('driving_reward_version', True), ('driving_reward_version', 2.),
    ('pose_detector_version', 3), ('motion_stall_grace_seconds', 0), ('landing_scale_deg', 0)])
def test_invalid_configuration_fails_closed(field, value):
    rows, cfg = trace([{}])
    cfg['visual_reward'][field] = value
    with pytest.raises(ValueError):
        _MODULE.audit_rewards(rows, cfg)


def test_monitor_reconstructs_rapid_lift_from_scalar_evidence_and_rejects_forgery():
    steps = [
        dict(angle=15., ground=_lift_ground()),
        dict(angle=31.6, ground=_lift_ground(rear_clearance_radii=None, min_wheel_clearance_radii=5.,
                                             single_wheel_contact=False)),
        dict(angle=49.98, ground=_lift_ground(rear_clearance_radii=.01, min_wheel_clearance_radii=.01,
                                              front_clearance_radii=5.44)),
        dict(angle=67.7, ground=_lift_ground(rear_clearance_radii=.2, min_wheel_clearance_radii=.2,
                                             front_clearance_radii=6.76)),
    ]
    rows, cfg = trace(steps, pose_detector_version=2, rapid_lift_cost_per_second=.8,
                      air_balance_episode_cap=.15)
    report = verify(rows, cfg)
    assert report['air_balance_penalty_total'] == pytest.approx(.15)
    assert rows[1]['wheel_lift_throttle_penalty'] == 0
    assert rows[2]['wheel_lift_throttle_penalty'] == pytest.approx(.1)
    assert rows[3]['wheel_lift_throttle_penalty'] == pytest.approx(.05)

    forged = copy.deepcopy(rows)
    forged[2]['body_angle_deg'] = 31.7
    forged[2]['reward'] = sum(forged[2].get(k, 0.) for k in _MODULE.AUDIT_COMPONENTS)
    assert not _MODULE.audit_rewards(forged, cfg)['passed']

    forged = copy.deepcopy(rows)
    forged[2]['wheel_lift_throttle_penalty'] = 0.
    forged[2]['reward_air_balance'] = 0.
    forged[2]['reward'] = sum(forged[2].get(k, 0.) for k in _MODULE.AUDIT_COMPONENTS)
    assert not _MODULE.audit_rewards(forged, cfg)['passed']


def test_monitor_rapid_lift_continuity_and_configuration_gate():
    rows, cfg = trace([
        dict(angle=15., ground=_lift_ground()),
        dict(angle=40., ground=_lift_ground(), generation=2),
        dict(angle=55., ground=_lift_ground(), generation=2),
        dict(angle=70., ground=_lift_ground(terrain_slope_under_deg=85.), generation=2),
    ], pose_detector_version=2, rapid_lift_cost_per_second=.5)
    verify(rows, cfg)
    assert rows[1]['wheel_lift_throttle_penalty'] == 0
    assert rows[2]['wheel_lift_throttle_penalty'] == pytest.approx(.0625)
    assert rows[3]['wheel_lift_throttle_penalty'] == 0

    with pytest.raises(ValueError):
        trace([dict(angle=15., action=1), dict(angle=40., action=1)],
              rapid_lift_cost_per_second=.5)
