"""Collector provenance rejects invented persistent-excursion costs."""
import pytest

from dawn_rl.live_env import TerminalBeforeDispatch
from dawn_rl.live_training import CollectionError, _audit_visual_reward, _extend_terminal
from dawn_rl.visual_reward import ToppleRiskTracker, VisualRewardConfig, VisualRewardShaper


def components(measured, angle, **updates):
    result = dict(reward_progress=.1, reward_terminal=0., reward_refuel=0., reward_stall=0.,
                  fuel_fraction=.6, body_angle_deg=angle, near_vertical_stall_seconds=0.,
                  stall_penalty_episode_total=0., refuel_events_paid=0, visual_measurement_ms=2.,
                  refuel_detected=False, visual_reward_suppressed=None,
                  reward_deferred=False, reward_deferred_seconds=0., distance_m=100.)
    result.update(measured)
    result.update(updates)
    return result


def sequence(angles=(70, 80, 90, 90, 88)):
    tracker = ToppleRiskTracker(VisualRewardConfig(topple_detector_version=2, topple_cost_per_second=.25))
    return [components(tracker.observe(angle, i*.1, contiguous=i != 0, eligible=True), angle)
            for i, angle in enumerate(angles)]


def audit(info):
    result = {}
    reward = sum(info.get(k, 0) for k in ('reward_progress', 'reward_terminal', 'reward_refuel',
                                        'reward_stall', 'reward_topple_risk'))
    _audit_visual_reward(result, info, reward)
    return result


def test_all_v2_rows_preserve_version_and_constant_memory_provenance():
    rows = sequence()
    for info in rows:
        result = audit(info)
        for key in ('topple_detector_version', 'topple_risk_confirmed', 'topple_risk_persisting',
                    'topple_risk_anchor_angle_deg', 'topple_risk_peak_angle_deg',
                    'topple_risk_sample_count', 'topple_risk_outward_rate_deg_s'):
            assert result[key] == info[key]
    assert audit(rows[-1])['topple_risk_outward_rate_deg_s'] == pytest.approx(-20)


@pytest.mark.parametrize('field', [
    'topple_detector_version', 'topple_risk_persisting', 'topple_risk_anchor_angle_deg',
    'topple_risk_peak_angle_deg', 'topple_risk_dt_seconds', 'topple_risk_sample_count',
    'topple_risk_sustained_seconds', 'topple_risk_charged_seconds', 'topple_penalty_episode_total',
])
def test_v2_persistent_cost_rejects_missing_fields(field):
    info = sequence()[-1]
    info.pop(field)
    with pytest.raises(CollectionError):
        audit(info)


@pytest.mark.parametrize('updates', [
    {'topple_detector_version': True}, {'topple_detector_version': 3},
    {'topple_risk_persisting': 1}, {'topple_risk_persisting': False},
    {'topple_risk_confirmed': False}, {'topple_risk_anchor_angle_deg': 64.9},
    {'topple_risk_anchor_angle_deg': 80}, {'topple_risk_peak_angle_deg': 87},
    {'topple_risk_peak_angle_deg': 181}, {'topple_risk_sample_count': 3},
    {'topple_risk_sample_count': 4.5}, {'topple_risk_outward_degrees': 1},
    {'topple_risk_outward_rate_deg_s': -361}, {'topple_risk_dt_seconds': .251},
    {'topple_risk_charged_seconds': .05}, {'topple_risk_sustained_seconds': .1},
    {'topple_penalty_incident_total': .501}, {'topple_penalty_episode_total': 1.001},
    {'reward_topple_risk': -.03}, {'body_angle_deg': 80},
    {'reward_deferred': True}, {'visual_reward_suppressed': 'distance_deferred'},
])
def test_v2_rejects_counterfeit_active_provenance(updates):
    info = sequence()[-1]
    info.update(updates)
    with pytest.raises(CollectionError):
        audit(info)


def test_confirmation_row_cannot_claim_a_charge_for_past_time():
    info = sequence()[2]
    info.update(reward_topple_risk=-.025, topple_risk_charged_seconds=.1,
                topple_penalty_incident_total=.025, topple_penalty_episode_total=.025)
    with pytest.raises(CollectionError, match='backfill'):
        audit(info)


def test_inactive_v2_may_preserve_episode_cap_but_no_incident_evidence():
    tracker = ToppleRiskTracker(VisualRewardConfig(topple_detector_version=2, topple_cost_per_second=.25))
    for i, angle in enumerate((70, 80, 90, 95)):
        tracker.observe(angle, i*.1, contiguous=i != 0, eligible=True)
    measured = tracker.observe(None, .4, contiguous=True, eligible=True)
    info = components(measured, None)
    assert audit(info)['topple_penalty_episode_total'] == pytest.approx(.025)
    info['topple_risk_peak_angle_deg'] = 90
    with pytest.raises(CollectionError, match='inactive'):
        audit(info)


def test_late_terminal_retains_v2_charge_and_preterminal_proof():
    original = sequence()[-1]
    audited = audit(original)
    audited.update(reward=.075, reward_deferred=False, reward_deferred_seconds=0.,
                   distance_m=100., outcome_observation_captured_at=100.,
                   outcome_source_sequence_id=2, outcome_stream_epoch=1,
                   outcome_observation_generation=1, outcome_history_invalidations=0)
    row = dict(rewards=.075, next_values=.4, terminated=False, truncated=False, audit=audited)
    previous = dict(observation_captured_at=100., source_sequence_id=2, observation_generation=1,
                    history_invalidations=0, history_valid_frames=4, episode_id=1,
                    stream_epoch=1, distance_m=100., game_state='gameplay')
    tracker = ToppleRiskTracker(VisualRewardConfig(topple_detector_version=2, topple_cost_per_second=.25))
    inactive = tracker.observe(None, 100.125, contiguous=False, eligible=False)
    following = dict(previous, observation_captured_at=100.125, source_sequence_id=3,
                     observation_generation=2, history_valid_frames=0, raw_distance_m=None,
                     distance_confidence=0., game_state='terminal')
    following.update(components(inactive, None, reward_progress=0., reward_terminal=-5.,
                                distance_m=None, visual_reward_suppressed='ineligible_frame'))
    _extend_terminal(row, previous, TerminalBeforeDispatch(-5., following))
    assert row['rewards'] == pytest.approx(-4.925)
    assert row['audit']['topple_detector_version'] == 2
    assert row['audit']['topple_risk_persisting'] is True
    assert row['audit']['topple_risk_anchor_angle_deg'] == 70
    assert row['audit']['topple_risk_peak_angle_deg'] == 90
    assert row['audit']['reward_topple_risk'] == pytest.approx(-.025)
    before = row['audit']['pre_terminal_visual_reward_evidence']
    assert before['topple_detector_version'] == 2
    assert before['topple_risk_persisting'] is True
    assert before['outcome_observation_captured_at'] == 100.


def test_deferred_distance_breaks_shaper_excursion_without_resetting_episode_cap():
    class Refuel:
        def reset(self):
            pass

        def update(self, *args, **kwargs):
            return None

    pose = {'value': 70.}
    shaper = VisualRewardShaper(
        VisualRewardConfig(topple_detector_version=2, topple_cost_per_second=.25),
        fuel_estimator=lambda *args, **kwargs: {'accepted': False},
        pose_estimator=lambda *args, **kwargs: {'pose_accepted': True, 'body_angle_deg': pose['value']},
        refuel_tracker=Refuel())
    for i, angle in enumerate((70., 80., 90., 95., 100., 105.)):
        pose['value'] = angle
        deferred = i == 4
        shaper.observe(object(), state='gameplay', timestamp=i*.1, sequence_id=i,
                       episode_id=0, stream_epoch=0, generation=1, invalidations=0,
                       distance_m=None if deferred else 100., progress_deferred=deferred)
        if deferred:
            assert shaper.last_info['reward_topple_risk'] == 0
            assert shaper.last_info['topple_risk_sample_count'] == 0
            assert shaper.last_info['topple_penalty_episode_total'] == pytest.approx(.025)
    assert shaper.last_info['topple_risk_sample_count'] == 1
    assert shaper.last_info['reward_topple_risk'] == 0
    assert shaper.last_info['topple_penalty_episode_total'] == pytest.approx(.025)
