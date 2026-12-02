"""Scalar excursion checks; these are not native-frame or learning evidence."""
import pytest

from dawn_rl.visual_reward import ToppleRiskTracker, VisualRewardConfig


def tracker(**kwargs):
    return ToppleRiskTracker(VisualRewardConfig(
        topple_detector_version=2, topple_cost_per_second=.25, **kwargs))


def feed(t, angles, *, start=0., interval=.1):
    return [t.observe(angle, start+i*interval, contiguous=i != 0, eligible=True)
            for i, angle in enumerate(angles)]


def test_v1_default_preserves_its_original_three_sample_rewards():
    legacy = ToppleRiskTracker(VisualRewardConfig(topple_cost_per_second=.25))
    rows = feed(legacy, [70, 80, 90, 100])
    assert [r['reward_topple_risk'] for r in rows] == pytest.approx([0, 0, -.0125, -.025])
    assert all(r['topple_detector_version'] == 1 for r in rows)


def test_slow_rotation_accumulates_beyond_latest_three_samples():
    rows = feed(tracker(), [65, 68, 71, 74, 77, 80, 83])
    assert not any(r['topple_risk_confirmed'] for r in rows[:5])
    assert rows[5]['topple_risk_confirmed'] is True
    assert rows[5]['topple_risk_sample_count'] == 6
    assert rows[5]['topple_risk_outward_degrees'] == 15
    assert rows[5]['reward_topple_risk'] == 0
    assert rows[5]['topple_risk_persisting'] is False
    assert rows[6]['reward_topple_risk'] == pytest.approx(-.025)
    assert rows[6]['topple_risk_persisting'] is True


def test_small_measured_inward_dip_preserves_excursion():
    rows = feed(tracker(), [67.32, 71.30, 71.10, 75.07, 80.12, 90.87, 97.17])
    assert rows[2]['topple_risk_sample_count'] == 3
    assert rows[2]['topple_risk_outward_rate_deg_s'] == pytest.approx(-2)
    assert rows[2]['topple_risk_anchor_angle_deg'] == 67.32
    assert rows[2]['topple_risk_peak_angle_deg'] == 71.30
    assert rows[5]['topple_risk_confirmed'] is True
    assert rows[5]['topple_risk_sample_count'] == 6
    assert rows[5]['reward_topple_risk'] == 0
    assert rows[6]['reward_topple_risk'] == pytest.approx(-.025)


def test_confirmed_plateau_and_small_inward_correction_charge_observed_time():
    rows = feed(tracker(), [70, 80, 90, 90, 88, 88])
    assert [r['reward_topple_risk'] for r in rows] == pytest.approx([0, 0, 0, -.025, -.025, -.025])
    assert rows[3]['topple_risk_outward_rate_deg_s'] == 0
    assert rows[4]['topple_risk_outward_rate_deg_s'] == pytest.approx(-20)
    assert rows[4]['topple_risk_confirmed'] is True
    assert rows[4]['topple_risk_persisting'] is True
    assert rows[4]['topple_risk_peak_angle_deg'] == 90


@pytest.mark.parametrize('angles', [[90]*10, [40, 50, 60, 64, 62, 50],
                                   [62, 74, 62, 38], [110, 100, 90, 80]])
def test_static_pose_low_tilt_and_recovered_bump_never_confirm(angles):
    rows = feed(tracker(), angles)
    assert not any(r['topple_risk_confirmed'] for r in rows)
    assert sum(r['reward_topple_risk'] for r in rows) == 0


def test_preconfirmation_five_degree_drawdown_is_inclusive():
    t = tracker()
    rows = feed(t, [70, 75, 70])
    assert rows[-1]['topple_risk_sample_count'] == 3
    row = t.observe(69.9, .3, contiguous=True, eligible=True)
    assert row['topple_risk_sample_count'] == 1
    assert row['topple_risk_anchor_angle_deg'] == 69.9
    assert row['topple_risk_dt_seconds'] == 0


def test_confirmed_ten_degree_recovery_ends_and_reseeds_incident():
    rows = feed(tracker(), [70, 80, 90, 90, 80.01, 80])
    assert rows[4]['topple_risk_persisting'] is True
    assert rows[5]['topple_risk_confirmed'] is False
    assert rows[5]['topple_risk_sample_count'] == 1
    assert rows[5]['topple_risk_anchor_angle_deg'] == 80
    assert rows[5]['topple_penalty_incident_total'] == 0
    assert rows[5]['topple_penalty_episode_total'] == pytest.approx(.05)


def test_below_entry_before_confirmation_resets_inactive():
    rows = feed(tracker(), [70, 67, 64])
    assert rows[-1]['topple_risk_sample_count'] == 0
    assert rows[-1]['topple_risk_anchor_angle_deg'] == 0


def test_below_exit_after_confirmation_never_charges_recovery_interval():
    rows = feed(tracker(), [65, 72, 79, 79, 59])
    assert rows[-1]['topple_risk_sample_count'] == 0
    assert rows[-1]['reward_topple_risk'] == 0
    assert rows[-1]['topple_penalty_episode_total'] == pytest.approx(.025)


@pytest.mark.parametrize('kind', ['missing', 'ineligible', 'context', 'gap', 'time', 'jump', 'rate'])
def test_evidence_breaks_do_not_charge_or_reset_episode_cap(kind):
    t = tracker()
    feed(t, [70, 80, 90, 95])
    args = dict(angle=100, timestamp=.4, contiguous=True, eligible=True)
    if kind == 'missing': args['angle'] = None
    if kind == 'ineligible': args['eligible'] = False
    if kind == 'context': args['contiguous'] = False
    if kind == 'gap': args['timestamp'] = 1
    if kind == 'time': args['timestamp'] = .3
    if kind == 'jump': args['angle'] = -100
    if kind == 'rate': args.update(angle=110, timestamp=.31)
    row = t.observe(**args)
    assert row['reward_topple_risk'] == 0
    assert row['topple_risk_confirmed'] is False
    assert row['topple_risk_persisting'] is False
    assert row['topple_risk_charged_seconds'] == 0
    assert row['topple_penalty_incident_total'] == 0
    assert row['topple_penalty_episode_total'] == pytest.approx(.025)
    assert row['topple_risk_sample_count'] == (0 if kind in ('missing', 'ineligible') else 1)


def test_negative_angles_have_identical_cost_and_risk_rates():
    a = feed(tracker(), [70, 80, 90, 90, 88])
    b = feed(tracker(), [-70, -80, -90, -90, -88])
    assert a == b


def test_source_time_not_sample_count_sets_postconfirmation_cost():
    totals = []
    for interval in (.05, .1):
        t = tracker()
        t.observe(70, 0, contiguous=False, eligible=True)
        t.observe(80, .1, contiguous=True, eligible=True)
        row = t.observe(90, .2, contiguous=True, eligible=True)
        assert row['topple_risk_charged_seconds'] == 0
        for i in range(1, round(.8/interval)+1):
            row = t.observe(90, .2+i*interval, contiguous=True, eligible=True)
        totals.append(row['topple_penalty_episode_total'])
    assert totals == pytest.approx([.2, .2])


def test_incident_and_episode_caps_survive_recovery_and_context_breaks():
    t = tracker(topple_incident_cap=.02, topple_episode_cap=.03)
    first = feed(t, [70, 80, 90, 95])
    second = feed(t, [70, 80, 90, 95], start=1.)
    third = feed(t, [70, 80, 90, 95], start=2.)
    assert -sum(r['reward_topple_risk'] for r in first) == pytest.approx(.02)
    assert -sum(r['reward_topple_risk'] for r in second) == pytest.approx(.01)
    assert sum(r['reward_topple_risk'] for r in third) == 0
    assert third[-1]['topple_risk_charged_seconds'] == pytest.approx(.1)
    t.reset()
    assert feed(t, [70, 80, 90, 95])[-1]['reward_topple_risk'] == pytest.approx(-.02)


def test_state_memory_does_not_grow_with_a_long_confirmed_plateau():
    t = tracker()
    feed(t, [70, 80, 90])
    for i in range(3, 300):
        row = t.observe(90, i*.1, contiguous=True, eligible=True)
    assert row['topple_risk_sample_count'] == 300
    assert len(t.samples) == 0
    assert len(t._excursion_last) == 2
    assert row['topple_penalty_episode_total'] == pytest.approx(.5)


@pytest.mark.parametrize('version', [True, 0, 4, 2., '2'])
def test_unknown_detector_versions_are_rejected(version):
    with pytest.raises(ValueError):
        VisualRewardConfig(topple_detector_version=version)


def test_v2_disabled_default_never_retains_an_excursion():
    t = ToppleRiskTracker(VisualRewardConfig(topple_detector_version=2))
    rows = feed(t, [70, 80, 90, 100])
    assert all(r['topple_risk_sample_count'] == 0 for r in rows)
    assert all(r['reward_topple_risk'] == 0 for r in rows)
