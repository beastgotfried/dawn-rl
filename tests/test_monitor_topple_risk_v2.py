"""Independent v2 reward replay, including forged provenance and legacy rows.

These tests are prepared while the original trainer is live and must only be
executed after the operator confirms its stopped checkpoint boundary.
"""
import copy

import pytest

from test_monitor_topple_risk import evidence, verify, audit_rewards, _MODULE


def v2(angles, **kwargs):
    overrides = {"topple_detector_version": 2, **kwargs.pop("overrides", {})}
    return evidence(angles, overrides=overrides, **kwargs)


def test_slow_excursion_confirms_without_hidden_three_sample_rate_floor():
    rows, cfg = v2([65, 67, 69, 71, 73, 75, 77, 79, 81])
    report = verify(rows, cfg)
    assert all(row['reward_topple_risk'] == 0 for row in rows[:8])
    assert rows[7]['topple_risk_confirmed'] is True
    assert rows[7]['topple_risk_persisting'] is False
    assert rows[7]['topple_risk_sample_count'] == 8
    assert rows[7]['topple_risk_anchor_angle_deg'] == 65
    assert rows[7]['topple_risk_peak_angle_deg'] == 79
    assert rows[8]['reward_topple_risk'] == pytest.approx(-.025)
    assert report['topple_detector_version'] == 2
    assert report['topple_penalty_total'] == pytest.approx(.025)


def test_confirmation_row_is_never_charged_and_plateau_remains_confirmed():
    rows, cfg = v2([65, 75, 85, 85, 84, 85])
    verify(rows, cfg)
    assert [row['reward_topple_risk'] for row in rows] == pytest.approx([0, 0, 0, -.025, -.025, -.025])
    assert rows[3]['topple_risk_persisting'] is True
    assert rows[3]['topple_risk_outward_rate_deg_s'] == 0
    assert rows[4]['topple_risk_outward_rate_deg_s'] == pytest.approx(-10)


@pytest.mark.parametrize('angles', [[59] * 12, [65] * 12, [84] * 12, [40, 50, 59, 55, 40]])
def test_successful_low_tilt_and_unconfirmed_static_high_tilt_have_no_topple_cost(angles):
    rows, cfg = v2(angles)
    report = verify(rows, cfg)
    assert not any(row['topple_risk_confirmed'] for row in rows)
    assert report['topple_penalty_total'] == 0


def test_preconfirmation_drawdown_at_five_degrees_preserves_anchor():
    rows, cfg = v2([65, 75, 70, 79, 79])
    verify(rows, cfg)
    assert rows[2]['topple_risk_sample_count'] == 3
    assert rows[2]['topple_risk_anchor_angle_deg'] == 65
    assert rows[3]['topple_risk_confirmed'] is True
    assert rows[4]['reward_topple_risk'] == pytest.approx(-.025)


def test_preconfirmation_drawdown_above_five_degrees_reseeds():
    rows, cfg = v2([65, 75, 69, 79, 83, 83])
    verify(rows, cfg)
    assert rows[2]['topple_risk_sample_count'] == 1
    assert rows[2]['topple_risk_anchor_angle_deg'] == 69
    assert rows[2]['topple_risk_dt_seconds'] == 0
    assert rows[4]['topple_risk_confirmed'] is True
    assert rows[5]['reward_topple_risk'] == pytest.approx(-.025)


def test_confirmed_ten_degree_recovery_reseeds_without_charging_exit_interval():
    rows, cfg = v2([65, 75, 85, 85, 75, 85, 89, 89])
    verify(rows, cfg)
    assert rows[3]['reward_topple_risk'] == pytest.approx(-.025)
    assert rows[4]['topple_risk_sample_count'] == 1
    assert rows[4]['topple_risk_confirmed'] is False
    assert rows[4]['topple_penalty_episode_total'] == pytest.approx(.025)
    assert rows[4]['reward_topple_risk'] == 0
    assert rows[7]['reward_topple_risk'] == pytest.approx(-.025)


def test_subentry_frame_clears_unconfirmed_excursion():
    rows, cfg = v2([65, 70, 64, 74, 84, 88, 88])
    verify(rows, cfg)
    assert rows[2]['topple_risk_sample_count'] == 0
    assert rows[2]['topple_risk_anchor_angle_deg'] == rows[2]['topple_risk_peak_angle_deg'] == 0
    assert rows[3]['topple_risk_anchor_angle_deg'] == 74


@pytest.mark.parametrize('angles', [
    [65, 75, 85, None, 65, 75, 85, 85],
    [65, 75, 85, 20, 65, 75, 85, 85],
    [65, 75, 140, 150, 160, 160],
    [65, 105, 115, 125, 125],
    [65, -75, -85, -95, -95],
    [-65, -75, -85, -85, -84],
    [150, 165, 178, -179, -175, -167],
])
def test_independent_replay_matches_bounded_jumps_missing_pose_and_wrapped_orientation(angles):
    verify(*v2(angles))


@pytest.mark.parametrize('kind', ['context', 'deferred', 'terminal', 'gap', 'repeat_time'])
def test_continuity_breaks_do_not_bridge_or_backcharge_confirmed_risk(kind):
    options = {}
    if kind == 'context':
        options['contexts'] = [1, 1, 1, 2, 2, 2, 2]
    elif kind == 'deferred':
        options['deferred'] = (3,)
    elif kind == 'terminal':
        options['terminals'] = (3,)
    elif kind == 'gap':
        options['stamps'] = [1, 1.1, 1.2, 1.6, 1.7, 1.8, 1.9]
    elif kind == 'repeat_time':
        options['stamps'] = [1, 1.1, 1.2, 1.2, 1.3, 1.4, 1.5]
    rows, cfg = v2([65, 75, 85, 85, 95, 105, 115], **options)
    verify(rows, cfg)
    assert rows[3]['reward_topple_risk'] == 0
    assert rows[3]['topple_risk_persisting'] is False


def test_cap_survives_missing_evidence_and_resets_only_for_new_episode():
    rows, cfg = v2([65, 75, 85, 85, None, 65, 75, 85, 85, 85],
                  overrides={'topple_incident_cap': .02, 'topple_episode_cap': .03})
    report = verify(rows, cfg)
    assert rows[3]['reward_topple_risk'] == pytest.approx(-.02)
    assert rows[4]['topple_penalty_episode_total'] == pytest.approx(.02)
    assert rows[8]['reward_topple_risk'] == pytest.approx(-.01)
    assert rows[9]['reward_topple_risk'] == 0
    assert report['topple_penalty_total'] == pytest.approx(.03)
    extra = copy.deepcopy(rows)
    for row in extra:
        row['rollout_index'] = 1
    assert verify(rows + extra, cfg)['topple_penalty_total'] == pytest.approx(.06)


@pytest.mark.parametrize('field,value', [
    ('topple_detector_version', 1), ('topple_detector_version', True), ('topple_detector_version', 3),
    ('topple_risk_anchor_angle_deg', 64), ('topple_risk_peak_angle_deg', 86),
    ('topple_risk_anchor_angle_deg', float('nan')), ('topple_risk_peak_angle_deg', -85),
    ('topple_risk_persisting', False), ('topple_risk_persisting', 1),
    ('topple_risk_confirmed', False), ('topple_risk_sample_count', 3),
    ('topple_risk_sample_count', 4.5), ('topple_risk_sustained_seconds', 9),
    ('topple_risk_outward_degrees', 19), ('topple_risk_outward_rate_deg_s', 1),
    ('topple_risk_dt_seconds', .2), ('topple_risk_charged_seconds', .2),
    ('topple_penalty_incident_total', .5), ('topple_penalty_episode_total', .5),
])
def test_forged_v2_provenance_fails_even_with_correct_reward_sum(field, value):
    rows, cfg = v2([65, 75, 85, 85])
    rows[-1][field] = value
    assert not audit_rewards(rows, cfg)['passed']


@pytest.mark.parametrize('field', ['topple_detector_version', 'topple_risk_persisting',
                                 'topple_risk_anchor_angle_deg', 'topple_risk_peak_angle_deg'])
def test_v2_requires_version_and_every_new_field_even_on_zero_charge_rows(field):
    rows, cfg = v2([65, 75, 85, 85])
    del rows[0][field]
    assert not audit_rewards(rows, cfg)['passed']


@pytest.mark.parametrize('index,cost', [(2, -.025), (3, 0), (3, -.05), (3, .025)])
def test_v2_rejects_retroactive_omitted_oversized_or_positive_cost(index, cost):
    rows, cfg = v2([65, 75, 85, 85])
    rows[index]['reward_topple_risk'] = cost
    rows[index]['reward'] = sum(rows[index][key] for key in _MODULE.ALL_COMPONENTS)
    assert not audit_rewards(rows, cfg)['passed']


def test_v1_configuration_and_absent_historical_version_keep_original_semantics():
    rows, cfg = evidence([65, 75, 85, 95])
    cfg['visual_reward'].pop('topple_detector_version', None)
    for row in rows:
        row.pop('topple_detector_version', None)
    assert verify(rows, cfg)['topple_penalty_total'] == pytest.approx(.0375)
    rows[-1]['topple_detector_version'] = 2
    assert not audit_rewards(rows, cfg)['passed']


def test_disabled_v2_keeps_zero_terms_and_requires_explicit_version():
    rows, cfg = v2([59] * 4)
    cfg['visual_reward']['topple_cost_per_second'] = 0
    report = verify(rows, cfg)
    assert report['topple_penalty_total'] == 0
    assert all(row['topple_risk_anchor_angle_deg'] == 0 for row in rows)
    del rows[-1]['topple_detector_version']
    assert not audit_rewards(rows, cfg)['passed']


@pytest.mark.parametrize('version', [0, 4, True, 2.0, '2'])
def test_rejects_invalid_configured_detector_version(version):
    rows, cfg = evidence([65, 75, 85])
    cfg['visual_reward']['topple_detector_version'] = version
    with pytest.raises(ValueError):
        audit_rewards(rows, cfg)


def test_v2_late_terminal_retains_gameplay_charge_without_charging_terminal_extension():
    rows, cfg = v2([65, 75, 85, 85])
    before = copy.deepcopy(rows[-1])
    row = rows[-1]
    row.update(late_terminal=True, terminated=True, reward_terminal=-5.0,
               reward=row['reward'] - 5, pre_terminal_reward_deferred=False,
               pre_terminal_visual_reward_evidence=before,
               terminal_extension_components={key: (-5.0 if key == 'reward_terminal' else 0.0)
                                              for key in _MODULE.ALL_COMPONENTS})
    verify(rows, cfg)
    row['pre_terminal_visual_reward_evidence']['topple_risk_anchor_angle_deg'] = 64
    assert not audit_rewards(rows, cfg)['passed']
