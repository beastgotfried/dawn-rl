"""Optional topple cost remains separate, supported, and legacy-compatible."""
from collections import defaultdict
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

from dawn_rl.live_env import TerminalBeforeDispatch
from dawn_rl.live_training import CollectionError, _audit_visual_reward, _extend_terminal


def components(**updates):
    info = dict(reward_progress=.1, reward_terminal=0., reward_refuel=0., reward_stall=0.,
                fuel_fraction=.6, body_angle_deg=85., near_vertical_stall_seconds=0.,
                stall_penalty_episode_total=0., refuel_events_paid=0, visual_measurement_ms=2.,
                refuel_detected=False, visual_reward_suppressed=None,
                refuel_event_timestamp=None, refuel_minimum_increase=None,
                refuel_confirmation_samples=None, refuel_confirmation_seconds=None,
                refuel_source_sequence_id=None, reward_deferred=False,
                reward_deferred_seconds=0., distance_m=100.)
    info.update(updates)
    return info


def risky(**updates):
    info = components(reward_topple_risk=-.0125, topple_risk_confirmed=True,
                      topple_risk_dt_seconds=.1, topple_risk_sustained_seconds=.2,
                      topple_risk_sample_count=3, topple_risk_outward_degrees=20.,
                      topple_risk_outward_rate_deg_s=100., topple_risk_charged_seconds=.05,
                      topple_penalty_incident_total=.0125, topple_penalty_episode_total=.0125)
    info.update(updates)
    return info


def test_historical_four_component_rows_default_optional_risk_to_zero():
    info = components()
    audit = {}
    _audit_visual_reward(audit, info, .1)
    assert audit['reward_topple_risk'] == 0.
    assert audit['topple_risk_confirmed'] is False
    assert 'reward_topple_risk' not in info


def test_confirmed_topple_cost_has_separate_additive_accounting():
    audit = {}
    _audit_visual_reward(audit, risky(), .0875)
    assert audit['reward_progress'] == .1
    assert audit['reward_topple_risk'] == -.0125
    assert audit['topple_penalty_episode_total'] == .0125
    assert audit['topple_risk_confirmed'] is True
    with pytest.raises(CollectionError, match='components disagree'):
        _audit_visual_reward({}, risky(), .1)


@pytest.mark.parametrize('field', [
    'topple_risk_confirmed', 'topple_risk_dt_seconds', 'topple_risk_sustained_seconds',
    'topple_risk_sample_count', 'topple_risk_outward_degrees', 'topple_risk_outward_rate_deg_s',
    'topple_risk_charged_seconds', 'topple_penalty_incident_total', 'topple_penalty_episode_total',
    'body_angle_deg', 'distance_m',
])
def test_negative_risk_cost_rejects_missing_provenance(field):
    info = risky()
    info.pop(field)
    with pytest.raises(CollectionError):
        _audit_visual_reward({}, info, .0875)


@pytest.mark.parametrize('updates', [
    {'reward_topple_risk': .0125}, {'topple_risk_confirmed': 1}, {'topple_risk_confirmed': False},
    {'topple_risk_dt_seconds': 0.}, {'topple_risk_dt_seconds': .251},
    {'topple_risk_sustained_seconds': .14}, {'topple_risk_sample_count': 2},
    {'topple_risk_sample_count': 3.5}, {'topple_risk_outward_degrees': 13.9},
    {'topple_risk_outward_rate_deg_s': 0.}, {'topple_risk_outward_rate_deg_s': 361.},
    {'topple_risk_charged_seconds': 0.}, {'topple_risk_charged_seconds': .11},
    {'topple_risk_charged_seconds': .06}, {'topple_penalty_incident_total': .001},
    {'topple_penalty_episode_total': .001}, {'topple_penalty_incident_total': -.001},
    {'body_angle_deg': 64.9}, {'body_angle_deg': 181.},
    {'reward_deferred': True}, {'visual_reward_suppressed': 'ineligible_frame'},
    {'visual_reward_suppressed': 'distance_deferred'},
])
def test_negative_risk_cost_rejects_inconsistent_provenance(updates):
    info = risky(**updates)
    with pytest.raises(CollectionError):
        _audit_visual_reward({}, info, .1 + info['reward_topple_risk'])


def test_late_terminal_keeps_risk_cost_and_original_confirmation_evidence():
    original = risky()
    audited = {}
    _audit_visual_reward(audited, original, .0875)
    audited.update(reward=.0875, reward_deferred=False, reward_deferred_seconds=0.,
                   distance_m=100., outcome_observation_captured_at=100.,
                   outcome_source_sequence_id=2, outcome_stream_epoch=1,
                   outcome_observation_generation=1, outcome_history_invalidations=0)
    row = dict(rewards=.0875, next_values=.4, terminated=False, truncated=False, audit=audited)
    previous = dict(observation_captured_at=100., source_sequence_id=2, observation_generation=1,
                    history_invalidations=0, history_valid_frames=4, episode_id=1,
                    stream_epoch=1, distance_m=100., game_state='gameplay')
    following = dict(previous, observation_captured_at=100.125, source_sequence_id=3,
                     observation_generation=2, history_valid_frames=0, raw_distance_m=None,
                     distance_confidence=0., game_state='terminal',
                     **components(reward_progress=0., reward_terminal=-5., body_angle_deg=None,
                                  distance_m=None, visual_reward_suppressed='ineligible_frame'))
    _extend_terminal(row, previous, TerminalBeforeDispatch(-5., following))
    assert row['rewards'] == pytest.approx(-4.9125)
    assert row['audit']['reward_topple_risk'] == -.0125
    assert row['audit']['terminal_extension_components']['reward_topple_risk'] == 0.
    before = row['audit']['pre_terminal_visual_reward_evidence']
    assert before['topple_risk_confirmed'] is True
    assert before['topple_risk_outward_degrees'] == 20.
    assert before['outcome_observation_captured_at'] == 100.


def test_window_report_keeps_measured_metres_separate_from_optional_risk_cost():
    path = Path(__file__).resolve().parents[1] / 'scripts/analyze_training_window.py'
    spec = importlib.util.spec_from_file_location('topple_window_analysis', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rollout = module.empty_rollout(Path('historical'), 0)
    legacy = dict(components(), reward=.1, distance_m=100., distance_confidence=1.,
                  outcome_observation_captured_at=1., policy_version=1)
    module.record_transition(rollout, legacy, .9, defaultdict(list))
    assert rollout['component_rows'] == 1
    assert rollout['reward_components']['reward_topple_risk'] == 0.
    modern = dict(risky(), reward=.0875, distance_m=101., distance_confidence=1.,
                  outcome_observation_captured_at=2., policy_version=1)
    module.record_transition(rollout, modern, .9, defaultdict(list))
    assert rollout['reward_components']['reward_topple_risk'] == -.0125
    assert rollout['reward_components']['reward_progress'] == .2
    assert rollout['episode_return'] == pytest.approx(.1875)
    assert rollout['max_trusted_distance_m'] == 101.
    invalid = deepcopy(modern)
    invalid['reward_topple_risk'] = None
    module.record_transition(rollout, invalid, .9, defaultdict(list))
    assert rollout['component_rows'] == 2
