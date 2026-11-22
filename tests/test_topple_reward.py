"""Bounded shaping checks use explicit scalar poses, never simulated frame claims."""
import pytest

from dawn_rl.visual_reward import ToppleRiskTracker, VisualRewardConfig


def tracker(**kwargs):
    return ToppleRiskTracker(VisualRewardConfig(topple_cost_per_second=.25, **kwargs))


def feed(t, angles, *, start=0., interval=.1):
    return [t.observe(a, start+i*interval, contiguous=i != 0, eligible=True)
            for i, a in enumerate(angles)]


def test_high_tilt_outward_rotation_requires_three_samples_and_duration():
    rows = feed(tracker(), [70., 80., 90., 100.])
    assert [r['reward_topple_risk'] for r in rows] == pytest.approx([0, 0, -.0125, -.025])
    assert rows[2]['topple_risk_confirmed'] is True
    assert rows[-1]['topple_penalty_episode_total'] == pytest.approx(.0375)


@pytest.mark.parametrize('angles', [[0, 20, 40, 60], [90]*8, [110, 100, 90, 80],
                                    [70, 72, 74, 75], [70, 90, 80, 100],
                                    [70, -110, -100], [170, -170, -160]])
def test_climbing_stationary_recovery_noise_and_flips_do_not_charge(angles):
    assert sum(r['reward_topple_risk'] for r in feed(tracker(), angles)) == 0


def test_negative_angle_rotation_is_symmetric():
    a = feed(tracker(), [70, 80, 90, 100])
    b = feed(tracker(), [-70, -80, -90, -100])
    assert [r['reward_topple_risk'] for r in a] == [r['reward_topple_risk'] for r in b]


@pytest.mark.parametrize('break_kind', ['missing', 'ineligible', 'context', 'gap', 'reverse_time'])
def test_broken_evidence_needs_new_confirmation(break_kind):
    t = tracker()
    feed(t, [70, 80, 90])
    args = dict(angle=100, timestamp=.3, contiguous=True, eligible=True)
    if break_kind == 'missing': args['angle'] = None
    if break_kind == 'ineligible': args['eligible'] = False
    if break_kind == 'context': args['contiguous'] = False
    if break_kind == 'gap': args['timestamp'] = 1.
    if break_kind == 'reverse_time': args['timestamp'] = .1
    row = t.observe(**args)
    assert row['reward_topple_risk'] == 0
    assert row['topple_penalty_episode_total'] == pytest.approx(.0125)


def test_incident_and_episode_caps_cannot_be_recharged_by_rocking():
    t = tracker(topple_incident_cap=.02, topple_episode_cap=.03)
    first = feed(t, [70, 80, 90, 100])
    second = feed(t, [70, 80, 90, 100], start=1.)
    third = feed(t, [70, 80, 90, 100], start=2.)
    assert -sum(r['reward_topple_risk'] for r in first) == pytest.approx(.02)
    assert -sum(r['reward_topple_risk'] for r in second) == pytest.approx(.01)
    assert sum(r['reward_topple_risk'] for r in third) == 0
    t.reset()
    assert -sum(r['reward_topple_risk'] for r in feed(t, [70, 80, 90, 100])) == pytest.approx(.02)


def test_actual_source_time_scales_cost_without_backfilling_confirmation():
    t = tracker()
    rows = feed(t, [70, 82, 94], interval=.125)
    assert rows[-1]['reward_topple_risk'] == pytest.approx(-.025)
    assert rows[-1]['topple_risk_dt_seconds'] == .125


def test_disabled_default_retains_old_rewards():
    assert sum(r['reward_topple_risk'] for r in feed(ToppleRiskTracker(VisualRewardConfig()),
                                                   [70, 80, 90, 100])) == 0
