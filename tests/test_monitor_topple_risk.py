"""Independent monitor replay of the optional bounded topple reward."""
import copy
from dataclasses import asdict
import importlib.util
from pathlib import Path

import pytest

from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper


_PATH = Path(__file__).resolve().parents[1] / 'scripts/hcr_monitor/record_monitor_verification.py'
_SPEC = importlib.util.spec_from_file_location('monitor_topple_audit', _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
audit_rewards = _MODULE.audit_rewards


class _NoRefuels:
    def reset(self):
        pass

    def update(self, *args, **kwargs):
        return None


def evidence(angles, *, overrides=None, contexts=None, deferred=(), terminals=(), stamps=None):
    cfg = VisualRewardConfig(topple_cost_per_second=.25, **(overrides or {}))
    current = {'angle': None}
    shaper = VisualRewardShaper(cfg,
        fuel_estimator=lambda *_args, **_kwargs: {'accepted': True, 'fill_fraction': .5},
        pose_estimator=lambda *_args, **_kwargs: {'pose_accepted': current['angle'] is not None,
                                                'body_angle_deg': current['angle']},
        refuel_tracker=_NoRefuels())
    rows = []
    for index, angle in enumerate(angles):
        current['angle'] = angle
        stamp = stamps[index] if stamps else 1+index*.1
        context = contexts[index] if contexts else 1
        terminal = index in terminals
        missing = index in deferred
        distance = None if missing or terminal else 0.0
        shaper.observe(object(), state='terminal' if terminal else 'gameplay',
            timestamp=stamp, sequence_id=index+10, episode_id=0, stream_epoch=context,
            generation=1, invalidations=0, distance_m=distance, progress_deferred=missing)
        info = dict(shaper.last_info)
        row = dict(event='transition', rollout_index=0, index=index, distance_m=distance,
            terminated=terminal, reward_progress=0.0, reward_terminal=-5.0 if terminal else 0.0,
            reward_deferred=missing, outcome_observation_captured_at=stamp,
            outcome_source_sequence_id=index+10, outcome_stream_epoch=context,
            outcome_observation_generation=1, outcome_history_invalidations=0, **info)
        if index == 0:
            row['reward_baseline'] = dict(distance_m=0.0, confidence=1.0, state_confidence=1.0,
                captured_at=stamp-.1, source_sequence_id=9, stream_epoch=context)
        row['reward'] = sum(row[name] for name in _MODULE.ALL_COMPONENTS)
        rows.append(row)
    configuration = {'reward': {'distance_scale': .1, 'terminal_penalty': -5.0},
                     'visual_reward': asdict(cfg)}
    return rows, configuration


def verify(rows, cfg):
    result = audit_rewards(rows, cfg)
    assert result['passed'], result
    return result['component_audit']


def test_replays_confirmed_rotation_with_explicit_expected_cost():
    rows, cfg = evidence([65, 75, 85, 95])
    report = verify(rows, cfg)
    assert [row['reward_topple_risk'] for row in rows] == pytest.approx([0, 0, -.0125, -.025])
    assert report['topple_penalty_total'] == pytest.approx(.0375)
    assert report['topple_confirmations_reconstructed'] == 2


@pytest.mark.parametrize('angles', [
    [65, 75, 85, 70, 80, 90],
    [65, 75, 85, None, 75, 85, 95],
    [65, 75, 85, 20, 75, 85, 95],
    [65, 75, 140, 150, 160],
    [65, -75, -85, -95],
    [-65, -75, -85, -95],
    [150, 165, 178, -179, -165],
    [65, 66, 67, 68, 69],
])
def test_replay_tracks_breaks_wraps_missing_pose_and_deadband(angles):
    verify(*evidence(angles))


@pytest.mark.parametrize('kind', ['context', 'deferred', 'terminal', 'gap', 'repeat_time'])
def test_replay_resets_continuity(kind):
    options = {}
    if kind == 'context':
        options['contexts'] = [1, 1, 1, 2, 2, 2]
    elif kind == 'deferred':
        options['deferred'] = (3,)
    elif kind == 'terminal':
        options['terminals'] = (5,)
    elif kind == 'gap':
        options['stamps'] = [1, 1.1, 1.2, 1.6, 1.7, 1.8]
    elif kind == 'repeat_time':
        options['stamps'] = [1, 1.1, 1.2, 1.2, 1.3, 1.4]
    verify(*evidence([65, 75, 85, 95, 105, 115], **options))


def test_incident_resets_but_episode_cap_persists():
    rows, cfg = evidence([65, 75, 85, 95, 20, 65, 75, 85, 95],
                        overrides={'topple_incident_cap': .02, 'topple_episode_cap': .03})
    report = verify(rows, cfg)
    assert rows[3]['topple_penalty_incident_total'] == pytest.approx(.02)
    assert rows[4]['topple_penalty_incident_total'] == 0
    assert rows[4]['topple_penalty_episode_total'] == pytest.approx(.02)
    assert report['topple_penalty_total'] == pytest.approx(.03)


def test_new_rollout_resets_episode_cap():
    rows, cfg = evidence([65, 75, 85, 95], overrides={'topple_episode_cap': .02})
    extra = copy.deepcopy(rows)
    for row in extra:
        row['rollout_index'] = 1
    report = verify(rows+extra, cfg)
    assert report['topple_penalty_total'] == pytest.approx(.04)


@pytest.mark.parametrize('field,value', [
    ('topple_risk_confirmed', False), ('topple_risk_confirmed', 1),
    ('topple_risk_dt_seconds', .2), ('topple_risk_sustained_seconds', 9),
    ('topple_risk_sample_count', 4), ('topple_risk_sample_count', 2.5),
    ('topple_risk_outward_degrees', 30), ('topple_risk_outward_rate_deg_s', 150),
    ('topple_risk_charged_seconds', .2), ('topple_penalty_incident_total', .4),
    ('topple_penalty_episode_total', .5), ('topple_penalty_episode_total', float('nan')),
])
def test_rejects_claimed_provenance_not_supported_by_measurements(field, value):
    rows, cfg = evidence([65, 75, 85])
    rows[-1][field] = value
    assert not audit_rewards(rows, cfg)['passed']


@pytest.mark.parametrize('cost', [.1, -.1, 0])
def test_rejects_wrong_cost_even_when_component_sum_is_consistent(cost):
    rows, cfg = evidence([65, 75, 85])
    rows[-1]['reward_topple_risk'] = cost
    rows[-1]['reward'] = sum(rows[-1][key] for key in _MODULE.ALL_COMPONENTS)
    assert not audit_rewards(rows, cfg)['passed']


@pytest.mark.parametrize('field', ['reward_topple_risk', 'topple_risk_dt_seconds', 'topple_risk_confirmed'])
def test_enabled_term_requires_new_evidence(field):
    rows, cfg = evidence([65, 75, 85])
    del rows[0][field]
    assert not audit_rewards(rows, cfg)['passed']


def test_old_four_components_remain_mandatory():
    rows, cfg = evidence([65, 75, 85])
    del rows[0]['reward_refuel']
    assert not audit_rewards(rows, cfg)['passed']


def test_historical_rows_omit_topple_component_and_evidence():
    rows, cfg = evidence([10, 20, 30])
    for key in list(cfg['visual_reward']):
        if key.startswith('topple_'):
            del cfg['visual_reward'][key]
    for row in rows:
        for key in list(row):
            if key.startswith('topple_') or key == 'reward_topple_risk':
                del row[key]
    report = verify(rows, cfg)
    assert report['topple_penalty_total'] == report['topple_charges_checked'] == 0


def test_late_terminal_preserves_prior_cost_and_forbids_extension_cost():
    rows, cfg = evidence([65, 75, 85])
    before = copy.deepcopy(rows[-1])
    row = rows[-1]
    row.update(late_terminal=True, terminated=True, reward_terminal=-5.0,
               reward=row['reward']-5, pre_terminal_reward_deferred=False,
               pre_terminal_visual_reward_evidence=before,
               terminal_extension_components={key: (-5.0 if key == 'reward_terminal' else 0.0)
                                              for key in _MODULE.ALL_COMPONENTS})
    verify(rows, cfg)
    row['terminal_extension_components']['reward_topple_risk'] = -.01
    row['reward_topple_risk'] -= .01
    row['reward'] -= .01
    assert not audit_rewards(rows, cfg)['passed']
