"""Independent v3 monitor replay: output claims are never trusted."""
from dataclasses import asdict
import copy
import importlib.util
from pathlib import Path

import pytest

from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper

_PATH = Path(__file__).resolve().parents[1] / 'scripts/hcr_monitor/record_monitor_verification.py'
_SPEC = importlib.util.spec_from_file_location('monitor_topple_audit_v3', _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
audit_rewards = _MODULE.audit_rewards


class _NoRefuels:
    def reset(self):
        pass

    def update(self, *args, **kwargs):
        return None


def evidence(angles, *, contexts=None, deferred=(), terminals=(), stamps=None,
             overrides=None, episode_ids=None):
    cfg = VisualRewardConfig(topple_detector_version=3, topple_cost_per_second=.25,
                             **(overrides or {}))
    current = {'angle': None}
    shaper = VisualRewardShaper(cfg,
        fuel_estimator=lambda *_args, **_kwargs: {'accepted': True, 'fill_fraction': .5},
        pose_estimator=lambda *_args, **_kwargs: {'pose_accepted': current['angle'] is not None,
                                                   'body_angle_deg': current['angle']},
        refuel_tracker=_NoRefuels())
    rows = []
    for index, angle in enumerate(angles):
        current['angle'] = angle
        stamp = stamps[index] if stamps else 1 + index*.1
        context = contexts[index] if contexts else 1
        episode = episode_ids[index] if episode_ids else 0
        terminal = index in terminals
        missing = index in deferred
        shaper.observe(object(), state='terminal' if terminal else 'gameplay',
                        timestamp=stamp, sequence_id=index+10, episode_id=episode,
                        stream_epoch=context, generation=1, invalidations=0,
                        distance_m=None if missing or terminal else 0.0,
                        progress_deferred=missing)
        info = dict(shaper.last_info)
        row = dict(event='transition', rollout_index=0,
                   batch_episode_index=episode, index=index,
                   distance_m=None if missing or terminal else 0.0,
                   terminated=terminal, reward_progress=0.0,
                   reward_terminal=-5.0 if terminal else 0.0,
                   reward_deferred=missing,
                   outcome_observation_captured_at=stamp,
                   outcome_source_sequence_id=index+10,
                   outcome_stream_epoch=context,
                   outcome_observation_generation=1,
                   outcome_history_invalidations=0, **info)
        if index == 0:
            row['reward_baseline'] = dict(distance_m=0.0, confidence=1.0,
                state_confidence=1.0, captured_at=stamp-.1,
                source_sequence_id=9, stream_epoch=context)
        row['reward'] = sum(row[name] for name in _MODULE.ALL_COMPONENTS)
        rows.append(row)
    config = {'reward': {'distance_scale': .1, 'terminal_penalty': -5.0},
              'visual_reward': asdict(cfg)}
    return rows, config


def verify(rows, config):
    result = audit_rewards(rows, config)
    assert result['passed'], result
    return result['component_audit']


@pytest.mark.parametrize('angles', [
    [150, 160, 174, 179, -179, -170, -160],
    [-150, -160, -174, -179, 179, 170, 160],
])
def test_replay_accepts_continuation_through_inversion(angles):
    rows, config = evidence(angles)
    report = verify(rows, config)
    assert all(row['topple_risk_recovery_reason'] is None for row in rows)
    assert report['topple_penalty_total'] == pytest.approx(.1)
    assert rows[-1]['topple_risk_relative_rotation_deg'] == pytest.approx(50 if angles[0] > 0 else -50)


@pytest.mark.parametrize('sign', [1, -1])
def test_replay_accepts_relative_reversal_and_does_not_charge_exit(sign):
    angles = [sign*a for a in (150, 160, 174, 179, -179, -170, -179, 179)]
    rows, config = evidence(angles)
    report = verify(rows, config)
    assert rows[-1]['topple_risk_recovery_reason'] == 'relative_reversal'
    assert rows[-1]['reward_topple_risk'] == 0
    assert report['topple_penalty_total'] == pytest.approx(.1)


def test_replay_accepts_upright_recovery_after_a_full_roll():
    rows, config = evidence([70, 80, 90, 120, 150, 179, -151, -121, -91, -61, -50])
    report = verify(rows, config)
    assert rows[-1]['topple_risk_recovery_reason'] == 'upright_orientation'
    assert rows[-1]['topple_penalty_incident_total'] == 0
    assert report['topple_penalty_total'] == pytest.approx(.175)


@pytest.mark.parametrize('kind', ['missing', 'context', 'gap', 'deferred'])
def test_replay_breaks_evidence_without_resetting_episode_or_incident_cap(kind):
    options = {}
    if kind == 'missing':
        angles = [70, 80, 90, 95, None, 100]
    else:
        angles = [70, 80, 90, 95, 100, 105]
    if kind == 'context': options['contexts'] = [1, 1, 1, 1, 2, 2]
    if kind == 'gap': options['stamps'] = [1, 1.1, 1.2, 1.3, 1.7, 1.8]
    if kind == 'deferred': options['deferred'] = (4,)
    rows, config = evidence(angles, **options)
    report = verify(rows, config)
    assert report['topple_penalty_total'] <= .5
    assert rows[4]['topple_risk_recovery_reason'] is None
    assert rows[4]['topple_penalty_incident_total'] == pytest.approx(.025)


@pytest.mark.parametrize('field,value', [
    ('topple_risk_anchor_signed_angle_deg', 71),
    ('topple_risk_relative_rotation_deg', 100),
    ('topple_risk_rotation_direction', -1),
    ('topple_risk_peak_outward_degrees', 99),
    ('topple_risk_reversal_degrees', 10),
    ('topple_risk_wrapped_delta_deg', 10),
    ('topple_risk_recovery_reason', 'relative_reversal'),
    ('topple_risk_break_reason', 'context'),
    ('topple_risk_confirmed', False),
    ('topple_risk_persisting', False),
    ('topple_risk_incident_confirmed', False),
    ('topple_risk_incident_direction', -1),
])
def test_forged_v3_provenance_fails_even_when_reward_sum_is_rewritten(field, value):
    rows, config = evidence([70, 80, 90, 95])
    rows[-1][field] = value
    rows[-1]['reward'] = sum(rows[-1][name] for name in _MODULE.ALL_COMPONENTS)
    assert not audit_rewards(rows, config)['passed']


@pytest.mark.parametrize('field', [
    'topple_detector_version', 'topple_risk_anchor_signed_angle_deg',
    'topple_risk_relative_rotation_deg', 'topple_risk_rotation_direction',
    'topple_risk_peak_outward_degrees', 'topple_risk_reversal_degrees',
    'topple_risk_wrapped_delta_deg', 'topple_risk_recovery_reason',
    'topple_risk_break_reason',
    'topple_risk_incident_confirmed', 'topple_risk_incident_direction',
])
def test_configured_v3_requires_every_audit_field(field):
    rows, config = evidence([70, 80, 90, 95])
    del rows[0][field]
    assert not audit_rewards(rows, config)['passed']


def test_deferred_row_cannot_pay_topple_or_claim_motion():
    rows, config = evidence([70, 80, 90, 95, 100], deferred=(4,))
    rows[-1]['reward_topple_risk'] = -.1
    rows[-1]['reward'] = sum(rows[-1][name] for name in _MODULE.ALL_COMPONENTS)
    assert not audit_rewards(rows, config)['passed']


def test_episode_identity_keeps_caps_separate_inside_one_optimizer_batch():
    rows, config = evidence([70, 80, 90, 95], episode_ids=[0, 0, 0, 0])
    extra, _ = evidence([70, 80, 90, 95], episode_ids=[1, 1, 1, 1])
    for row in extra:
        row['rollout_index'] = 0
    report = verify(rows + extra, config)
    assert report['topple_penalty_total'] == pytest.approx(.05)


def test_late_terminal_extension_cannot_pay_visual_v3_cost():
    rows, config = evidence([70, 80, 90, 95])
    before = copy.deepcopy(rows[-1])
    row = rows[-1]
    row.update(late_terminal=True, terminated=True, reward_terminal=-5.0,
               reward=row['reward']-5, pre_terminal_reward_deferred=False,
               pre_terminal_visual_reward_evidence=before,
               terminal_extension_components={name: (-5.0 if name == 'reward_terminal' else 0.0)
                                              for name in _MODULE.ALL_COMPONENTS})
    verify(rows, config)
    row['terminal_extension_components']['reward_topple_risk'] = -.01
    row['reward_topple_risk'] -= .01
    row['reward'] -= .01
    assert not audit_rewards(rows, config)['passed']


def test_invalid_v3_configuration_version_fails_closed():
    rows, config = evidence([70, 80, 90])
    config['visual_reward']['topple_detector_version'] = 2
    assert not audit_rewards(rows, config)['passed']


def collector_audit(info):
    from dawn_rl.live_training import _audit_visual_reward
    result = {}
    _audit_visual_reward(result, info, info['reward'])
    return result


@pytest.mark.parametrize('angles', [
    [70,80,90,95,None,100,110,120,125],
    [150,160,174,179,-179,-170,-179,179],
    [-150,-160,-174,-179,179,170,160],
    [70,80,90,120,150,179,-151,-121,-91,-61,-50],
])
def test_collector_accepts_measured_relative_rows_and_preserves_every_field(angles):
    rows, _ = evidence(angles)
    for row in rows:
        audited = collector_audit(row)
        for field in (*_MODULE.TOPPLE_V3_FIELDS, *_MODULE.TOPPLE_V3_REASONS):
            assert audited[field] == row[field]


@pytest.mark.parametrize('field,value', [
    ('topple_risk_anchor_signed_angle_deg',71),
    ('topple_risk_relative_rotation_deg',26),
    ('topple_risk_rotation_direction',-1),
    ('topple_risk_peak_outward_degrees',40),
    ('topple_risk_reversal_degrees',10),
    ('topple_risk_wrapped_delta_deg',10),
    ('topple_risk_recovery_reason','relative_reversal'),
    ('topple_risk_break_reason','context'),
    ('topple_risk_charged_seconds',.2),
    ('topple_penalty_incident_total',.51),
    ('topple_risk_incident_confirmed',False),
    ('topple_risk_incident_direction',-1),
])
def test_collector_rejects_counterfeit_relative_pose_algebra_and_cost(field,value):
    from dawn_rl.live_training import CollectionError
    rows,_ = evidence([70,80,90,95])
    row=rows[-1]
    row[field]=value
    with pytest.raises(CollectionError):
        collector_audit(row)


def test_collector_late_terminal_preserves_preterminal_relative_evidence():
    from dawn_rl.live_env import TerminalBeforeDispatch
    from dawn_rl.live_training import _extend_terminal
    rows,_=evidence([70,80,90,95])
    original=rows[-1]
    audited=collector_audit(original)
    audited.update(reward=original['reward'],reward_deferred=False,reward_deferred_seconds=0.,
                   distance_m=0.,outcome_observation_captured_at=100.,
                   outcome_source_sequence_id=2,outcome_stream_epoch=1,
                   outcome_observation_generation=1,outcome_history_invalidations=0)
    row=dict(rewards=original['reward'],next_values=.4,terminated=False,truncated=False,audit=audited)
    previous=dict(observation_captured_at=100.,source_sequence_id=2,observation_generation=1,
                  history_invalidations=0,history_valid_frames=4,episode_id=1,
                  stream_epoch=1,distance_m=0.,game_state='gameplay')
    inactive_rows,_=evidence([None],terminals=(0,))
    following=dict(previous,observation_captured_at=100.125,source_sequence_id=3,
                   observation_generation=2,history_valid_frames=0,raw_distance_m=None,
                   distance_confidence=0.,game_state='terminal')
    following.update(inactive_rows[0])
    following.update(distance_m=None,reward_deferred=False,reward_deferred_seconds=0.)
    _extend_terminal(row,previous,TerminalBeforeDispatch(-5.,following))
    assert row['rewards']==pytest.approx(original['reward']-5.)
    for field in (*_MODULE.TOPPLE_V3_FIELDS,*_MODULE.TOPPLE_V3_REASONS,'topple_risk_incident_confirmed'):
        assert row['audit'][field]==original[field]
        assert row['audit']['pre_terminal_visual_reward_evidence'][field]==original[field]


@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('scenario', ['saturated_six_degree_dip', 'inversion_context', 'real_recovery'])
def test_retained_incident_replay_and_collector_accept_corrected_gap_sequences(sign, scenario):
    options = {}
    if scenario == 'saturated_six_degree_dip':
        angles = [70,80,90]+[95]*22+[None,95,89,99,109,114,119]
    elif scenario == 'inversion_context':
        angles = [150,160,174,179,-179,-170,-160,-150,-140,-130]
        options['contexts'] = [1]*6+[2]*4
    else:
        angles = [70,80,90,95,None,130,124,120]
    angles = [None if a is None else sign*a for a in angles]
    rows, config = evidence(angles, **options)
    report = verify(rows, config)
    for row in rows:
        audited = collector_audit(row)
        assert audited['topple_risk_incident_confirmed'] == row['topple_risk_incident_confirmed']
        assert audited['topple_risk_incident_direction'] == row['topple_risk_incident_direction']
    if scenario == 'saturated_six_degree_dip':
        assert report['topple_penalty_total'] == pytest.approx(.5)
        assert not any(row['topple_risk_recovery_reason'] for row in rows)
    elif scenario == 'inversion_context':
        assert not any(row['topple_risk_recovery_reason'] for row in rows)
        assert rows[-1]['topple_risk_incident_direction'] == sign
    else:
        assert rows[-2]['topple_risk_recovery_reason'] is None
        assert rows[-1]['topple_risk_recovery_reason'] == 'relative_reversal'
        assert rows[-1]['topple_penalty_incident_total'] == 0


def test_independent_replay_rejects_locally_consistent_six_degree_false_recovery():
    rows, config = evidence([70,80,90]+[95]*22+[None,95,89])
    # Forge a locally plausible fresh-candidate row like the former bug. Only
    # replaying the prior confirmed incident proves this six-degree reset false.
    fresh, _ = evidence([89])
    for key in (*_MODULE.TOPPLE_FIELDS, *_MODULE.TOPPLE_V2_FIELDS, *_MODULE.TOPPLE_V3_FIELDS,
                *_MODULE.TOPPLE_V3_REASONS, 'topple_risk_confirmed',
                'topple_risk_persisting', 'topple_risk_incident_confirmed'):
        rows[-1][key] = fresh[0][key]
    rows[-1]['topple_penalty_episode_total'] = .5
    rows[-1]['topple_risk_recovery_reason'] = 'relative_reversal'
    assert not audit_rewards(rows, config)['passed']

