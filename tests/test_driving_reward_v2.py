"""P2 reward contracts through actual environment, collector and audit paths."""
from dataclasses import replace

import numpy as np
import pytest

from dawn_rl.live_env import LiveEnvironmentError, TerminalBeforeDispatch
from dawn_rl.live_training import CollectionError, CollectorConfig, _audit_visual_reward, collect_rollout
from dawn_rl.race_vision import ProgressReward, RaceReading
from dawn_rl.visual_reward import DRIVING_FIELDS, VisualRewardConfig, VisualRewardShaper
from test_visual_reward_integration import (EventTracker, SyntheticCollection, bare_env, sample,
                                            small_trainer)

COMPONENTS = ('reward_progress', 'reward_terminal', 'reward_refuel', 'reward_stall',
              'reward_topple_risk', 'reward_air_balance', 'reward_recovery', 'reward_landing')


class Harness:
    def __init__(self, **config):
        self.cfg = VisualRewardConfig(driving_reward_version=2, **config)
        self.pose = dict(pose_accepted=True, body_angle_deg=0., ground=dict(
            ground_valid=True, airborne=False, single_wheel_contact=False,
            min_wheel_clearance_radii=0., rear_clearance_radii=0., front_clearance_radii=0.,
            terrain_slope_under_deg=0., terrain_slope_ahead_deg=0.))
        self.shaper = VisualRewardShaper(self.cfg,
            fuel_estimator=lambda *_args, **_kw: dict(accepted=True, fill_fraction=.5),
            pose_estimator=lambda *_args, **_kw: self.pose,
            refuel_tracker=EventTracker())
        self.env = bare_env(self.shaper)
        self.env.reward = ProgressReward(distance_scale=.1, missing_grace_seconds=4., version=2)
        self.env.reward.reset(RaceReading('gameplay', 100., 1.), 100.)
        self.seq = 800
        self.info = None

    def step(self, distance=100., *, angle=0., action=1, **snapshot):
        self.pose['body_angle_deg'] = angle
        self.seq += 1
        generation = snapshot.pop('generation', 1)
        frame = replace(sample(self.seq, distance=distance, pixels=np.zeros((2, 2, 3), np.uint8), **snapshot), generation=generation)
        reward = self.env._advance_reward(frame, action=action)
        self.info = dict(self.env._reward_info(frame), game_state=frame.reading.state,
                         observation_captured_at=frame.captured_at, source_sequence_id=frame.sequence_id)
        audited = {}
        _audit_visual_reward(audited, self.info, reward, expected_config=self.cfg)
        assert sum(self.info[name] for name in COMPONENTS) == pytest.approx(reward)
        return reward


@pytest.mark.parametrize('bad', [True, 0, 3, 2.0])
def test_versions_are_explicit_and_validated(bad):
    with pytest.raises(ValueError):
        VisualRewardConfig(driving_reward_version=bad)
    with pytest.raises(ValueError):
        ProgressReward(version=bad)


def test_opt_in_versions_must_agree_before_reward_mutation():
    h = Harness()
    h.env.reward.version = 1
    with pytest.raises(LiveEnvironmentError, match='versions must agree'):
        h.step()
    assert h.env.reward.timestamp == 100.


def test_new_frontier_only_and_strategic_reverse_is_neutral():
    h = Harness()
    assert [h.step(d) for d in (101, 100, 99, 100, 101, 102)] == pytest.approx([.1, 0, 0, 0, 0, .1])
    assert h.info['progress_max_distance_m'] == 102
    assert h.info['reward_stall'] == 0


@pytest.mark.parametrize('action', [1, 2])
def test_upright_held_pedal_stall_is_bounded_and_backing_breaks_it(action):
    h = Harness(motion_stall_grace_seconds=.25, stall_episode_cap=.03)
    assert sum(h.step(action=action) for _ in range(20)) == pytest.approx(-.03)
    assert h.info['driving_stall_reason'] == 'held_pedal'
    assert h.info['body_angle_deg'] == 0
    assert h.info['near_vertical_stall_seconds'] == 0
    h.env._stream_epoch += 1
    assert sum(h.step(action=action) for _ in range(10)) == 0
    assert h.info['stall_penalty_episode_total'] == pytest.approx(.03)
    h = Harness(motion_stall_grace_seconds=.25)
    assert [h.step(100-i, action=2) for i in range(20)] == [0] * 20
    assert h.info['driving_no_motion_seconds'] == 0


def test_coast_and_alternating_actions_do_not_imply_held_pedal_stall():
    h = Harness(motion_stall_grace_seconds=.25)
    assert sum(h.step(action=0) for _ in range(20)) == 0
    assert sum(h.step(action=1 + i % 2) for i in range(20)) == 0


def test_recovery_requires_new_frontier_and_is_paid_once():
    h = Harness(motion_stall_grace_seconds=.25)
    for _ in range(5):
        h.step()
    assert h.info['driving_recovery_armed']
    for distance in (99, 98, 99, 100, 101):
        h.step(distance, action=2)
        assert h.info['reward_recovery'] == 0
    assert h.step(102) == pytest.approx(.2)
    assert h.info['reward_recovery'] == .1
    assert h.info['driving_recovery_confirmed']
    assert h.step(103) == pytest.approx(.1)
    assert h.info['reward_recovery'] == 0
    for d in (101, 102, 103):
        assert h.step(d) == 0


@pytest.mark.parametrize('kind', ['pose', 'ground', 'deferred', 'stream', 'generation'])
def test_missing_or_discontinuous_evidence_cancels_recovery_without_renewing_budgets(kind):
    h = Harness(motion_stall_grace_seconds=.25)
    for _ in range(5):
        h.step()
    paid = h.info['stall_penalty_episode_total']
    if kind == 'pose':
        h.pose['pose_accepted'] = False
        h.step()
        h.pose['pose_accepted'] = True
    elif kind == 'ground':
        h.pose['ground']['ground_valid'] = False
        h.step()
        h.pose['ground']['ground_valid'] = True
    elif kind == 'deferred':
        assert h.step(None, confidence=0.) == 0
    elif kind == 'generation':
        h.step(generation=2)
    else:
        h.env._stream_epoch += 1
        h.step()
    assert not h.info['driving_recovery_armed']
    h.step(103)
    assert h.info['reward_recovery'] == 0
    assert h.info['stall_penalty_episode_total'] == paid


def test_resumed_or_discontinuous_progress_establishes_frontier_without_gap_reward():
    h = Harness()
    h.step(101)
    h.step(None, confidence=0.)
    assert h.step(105) == 0
    assert h.step(106) == pytest.approx(.1)
    h.env._stream_epoch += 1
    assert h.step(110) == 0
    assert h.step(111) == pytest.approx(.1)


def test_prolonged_inversion_has_one_cost_and_recovery_cannot_be_farmed():
    h = Harness(inverted_grace_seconds=.25, motion_stall_grace_seconds=.25,
                topple_detector_version=3, topple_cost_per_second=.25,
                air_balance_cost_per_second=.5, recovery_episode_cap=.1)
    rewards = [h.step(angle=160, action=0) for _ in range(10)]
    assert sum(rewards) == pytest.approx(-.12 * .875)
    assert h.info['reward_topple_risk'] == h.info['reward_air_balance'] == 0
    assert h.info['driving_stall_reason'] == 'inverted'
    assert h.step(103) == pytest.approx(.4)
    for _ in range(6):
        h.step(103, angle=160)
    h.step(106)
    assert h.info['reward_recovery'] == 0
    assert h.info['driving_recovery_total'] == .1


@pytest.mark.parametrize('field,value', [
    ('driving_evidence_eligible', False), ('driving_contiguous', False),
    ('driving_grounded', False), ('driving_distance_delta_m', -1.),
    ('driving_action', 0), ('driving_stall_charged_seconds', 0),
    ('driving_no_motion_seconds', 0), ('progress_new_max_m', 1.),
    ('driving_reward_version', 1), ('reward_progress_version', 1),
])
def test_collector_audit_rejects_forged_stall_provenance(field, value):
    h = Harness(motion_stall_grace_seconds=.25)
    for _ in range(5):
        reward = h.step()
    info = dict(h.info, **{field: value})
    with pytest.raises((CollectionError, ValueError)):
        _audit_visual_reward({}, info, reward, expected_config=h.cfg)


class P2Collection(SyntheticCollection):
    def __init__(self, trainer, *, late=False):
        super().__init__(trainer)
        self.harness = Harness(inverted_grace_seconds=.25)
        self.visual_reward = self.harness.shaper
        self.late = late

    def step(self, action):
        self.index += 1
        self.now += .125
        terminal = self.index == 6
        reward = self.harness.step(None if terminal else (103. if self.index == 5 else 100.),
            angle=160. if self.index < 5 else 0., action=action,
            state='terminal' if terminal else 'gameplay', confidence=0. if terminal else 1.)
        info = dict(self.metadata(terminal=terminal), **self.harness.info,
                    action_accepted=True, executed_action=int(action),
                    action_source_sequence_id=self.index)
        # Use the same metadata as real collection for source history.
        info.update(self.metadata(terminal=terminal))
        info['distance_m'] = self.harness.info['distance_m']
        if terminal and self.late:
            raise TerminalBeforeDispatch(reward, info)
        self.actions.append(action)
        return self.observation(), reward, terminal, False, info


@pytest.mark.parametrize('late', [False, True])
def test_real_collector_reconciles_metrics_and_terminal_evidence(small_trainer, late):
    env = P2Collection(small_trainer, late=late)
    result = collect_rollout(small_trainer, env, CollectorConfig(max_steps=8), clock=lambda: env.now)
    assert env.halted
    assert result.metrics['reward_recovery'] == pytest.approx(.1)
    assert result.metrics['successful_recoveries'] == 1
    assert result.metrics['episode_return'] == pytest.approx(.3 + .1 - .015 - 5)
    assert sum(result.metrics[name] for name in COMPONENTS) == pytest.approx(result.metrics['episode_return'])
    last = result.transitions[-1]
    assert last['terminated']
    assert all(type(row['reward_progress_version']) is int for row in result.transitions)
    assert all(type(row['driving_action']) is int for row in result.transitions)
    if late:
        assert last['reward_recovery'] == .1
        assert last['driving_recovery_confirmed'] is True
        assert last['pre_terminal_visual_reward_evidence']['reward_recovery'] == .1
        assert last['terminal_extension_components']['reward_recovery'] == 0
        assert all(field in last for field in DRIVING_FIELDS)


def test_p2_air_and_landing_costs_distinguish_stable_and_uncontrolled_landings():
    from test_v8_air_balance import _ground
    totals = []
    for crooked in (False, True):
        h = Harness(air_balance_cost_per_second=.5, landing_impact_cost_scale=1.,
                    topple_detector_version=3, topple_cost_per_second=.5)
        air_cost = 0.
        for i, clearance in enumerate((.1, 1.2, 1.8, 1.1, .8, .15)):
            h.pose['ground'] = _ground(rear=clearance, front=clearance)
            h.step(100+i, angle=-10. * i if crooked else 0., action=0)
            air_cost += h.info['reward_air_balance']
            assert h.info['reward_topple_risk'] == 0  # one posture mechanism
            assert h.info['reward_recovery'] == 0  # landing is never a bonus farm
        assert h.info['air_balance_phase'] == 'touchdown'
        totals.append(air_cost)
    assert totals[0] == 0
    assert totals[1] < -.5


@pytest.mark.parametrize('missing', ['distance', 'terrain'])
def test_p2_air_evidence_gap_cannot_create_phantom_landing_or_inferred_cost(missing):
    from test_v8_air_balance import _ground
    h = Harness(air_balance_cost_per_second=1., landing_impact_cost_scale=1.)
    for i in range(4):
        h.pose['ground'] = _ground(rear=1., front=1.)
        h.step(100+i, angle=-45.)
    if missing == 'terrain':
        h.pose['ground'] = _ground(rear=1., front=1., slope_under=None, slope_ahead=None)
        h.step(104, angle=-45.)
    else:
        h.step(None, angle=-45., confidence=0.)
    assert h.info['reward_air_balance'] == 0
    h.pose['ground'] = _ground()
    h.step(105, angle=-45.)
    assert h.info['air_balance_touchdown_penalty'] == 0
    assert h.info['air_balance_phase'] == 'grounded'


def test_trophy_inversion_requires_roof_or_pair_evidence():
    h = Harness(pose_detector_version=2, inverted_grace_seconds=.25)
    g = h.pose['ground']
    g.update(min_wheel_clearance_radii=2.7, front_clearance_radii=2.7, rear_clearance_radii=2.8)
    assert sum(h.step(angle=177, action=0) for _ in range(5)) == 0
    g['roof_contact'] = True
    assert sum(h.step(angle=177, action=0) for _ in range(5)) < 0
    assert h.info['roof_contact'] and h.info['driving_stall_reason'] == 'inverted'
    assert h.info['reward_air_balance'] == 0 and h.info['front_clearance_radii'] == 2.7
    g.update(roof_contact=False, front_clearance_radii=None, min_wheel_clearance_radii=0.)
    assert sum(h.step(angle=177, action=0) for _ in range(5)) == 0


def test_landing_credit_requires_new_distance_stable_angle_and_budget():
    from test_v8_air_balance import _ground
    h = Harness(stable_landing_bonus=.05, stable_landing_episode_cap=.07, landing_impact_cost_scale=.15)
    def land(distance, angle=0.):
        for i, clearance in enumerate((.1, 1.2, 1.8, 1.1, .8, .15)):
            h.pose['ground'] = _ground(rear=clearance, front=clearance)
            h.step(distance if i == 5 else distance-1, angle=angle, action=0)
        return h.info['reward_landing']
    assert land(101.) == .05
    assert land(101.) == 0
    assert land(102., -45.) == 0
    assert land(103.) == pytest.approx(.02)
    assert land(104.) == 0


def test_each_p2_audit_field_is_required():
    h = Harness()
    reward = h.step()
    for field in DRIVING_FIELDS:
        info = dict(h.info)
        info.pop(field)
        with pytest.raises((CollectionError, ValueError)):
            _audit_visual_reward({}, info, reward, expected_config=h.cfg)


def test_p2_progress_reward_keeps_physical_jump_guard_and_terminal_penalty():
    from dawn_rl.race_vision import RewardUnavailable
    reward = ProgressReward(version=2, distance_scale=.1, missing_grace_seconds=1.)
    reward.reset(RaceReading('gameplay', 0., 1.), 0.)
    with pytest.raises(RewardUnavailable):
        reward.advance(RaceReading('gameplay', 100., 1.), .125)
    assert reward.advance(RaceReading('gameplay', 1., 1.), .125) == pytest.approx(.1)
    assert reward.advance(RaceReading('terminal', 2., 1., 'crash'), .25) == -5
    assert reward.last_info['progress_new_max_m'] == 0


def test_late_terminal_preserves_air_cost_and_its_ground_provenance():
    from dawn_rl.live_training import _extend_terminal
    from test_v8_air_balance import _ground
    h = Harness(air_balance_cost_per_second=1.)
    h.pose['ground'] = _ground(rear=1., front=1.)
    h.step(100, angle=-40.)
    reward = h.step(101, angle=-50.)
    before = dict(h.info)
    audited = {}
    _audit_visual_reward(audited, before, reward, expected_config=h.cfg)
    audited.update(reward=reward, reward_deferred=False, reward_deferred_seconds=0.,
                   distance_m=101.)
    row = dict(rewards=reward, next_values=.4, terminated=False, truncated=False, audit=audited)
    terminal_reward = h.step(None, state='terminal', confidence=0.)
    terminal = dict(h.info, game_state='terminal')
    _extend_terminal(row, before, TerminalBeforeDispatch(terminal_reward, terminal), expected_config=h.cfg)
    assert row['audit']['reward_air_balance'] == before['reward_air_balance']
    provenance = row['audit']['pre_terminal_visual_reward_evidence']
    assert provenance['ground_valid'] is True
    assert provenance['airborne'] is True
    assert provenance['reward_air_balance'] == before['reward_air_balance']
    assert row['audit']['terminal_extension_components']['reward_air_balance'] == 0
    assert sum(row['audit'][name] for name in COMPONENTS) == pytest.approx(row['rewards'])


def _lift_ground(**changes):
    ground = dict(ground_valid=True, airborne=False, single_wheel_contact=True,
                  rear_clearance_radii=.1, front_clearance_radii=5.,
                  min_wheel_clearance_radii=.1, terrain_slope_under_deg=None,
                  terrain_slope_ahead_deg=None)
    return {**ground, **changes}


def test_rapid_lift_keeps_pose_but_never_infers_wheels_or_slope():
    h = Harness(pose_detector_version=2, rapid_lift_cost_per_second=.8)
    h.pose['ground'] = _lift_ground(rear_clearance_radii=None, min_wheel_clearance_radii=5.,
                                    single_wheel_contact=False)
    h.step(angle=15.)
    assert h.step(angle=31.6) == 0
    h.pose['ground'] = _lift_ground()
    assert h.step(angle=49.98) == pytest.approx(-.1)
    assert h.info['wheel_lift_throttle_penalty'] == pytest.approx(.1)
    assert h.info['air_balance_phase'] == 'unknown'
    assert h.info['pitch_vs_terrain_deg'] is None
    assert h.step(angle=67.7) == pytest.approx(-.1)


@pytest.mark.parametrize('previous, angle, action, changes', [
    (24., 40., 0, {}), (24., 40., 2, {}), (24., 40., 1, {'airborne': True}),
    (24., 40., 1, {'single_wheel_contact': False}), (24., 40., 1, {'ground_valid': False}),
    (24., 40., 1, {'front_clearance_radii': None}), (24., 40., 1, {'rear_clearance_radii': None}),
    (24., 40., 1, {'rear_clearance_radii': -.16}), (24., 40., 1, {'rear_clearance_radii': .56}),
    (24., 40., 1, {'min_wheel_clearance_radii': 2.}), (24., 40., 1, {'min_wheel_clearance_radii': None}),
    (24., 40., 1, {'front_clearance_radii': 2.5}), (24., 40., 1, {'terrain_slope_under_deg': 43.}),
    (24., 40., 1, {'terrain_slope_under_deg': 65.}), (24., 40., 1, {'terrain_slope_ahead_deg': 41.}),
    (10., 26., 1, {'terrain_slope_under_deg': -18.}), (10., 26., 1, {'terrain_slope_ahead_deg': -15.}),
    (None, 40., 1, {}), (35., 40., 1, {}), (55., 40., 1, {}), (-12., 40., 1, {}),
    (5., 23., 1, {}), (65., 82., 1, {}),
])
def test_rapid_lift_rejects_unverified_or_corrective_motion(previous, angle, action, changes):
    h = Harness(pose_detector_version=2, rapid_lift_cost_per_second=1.)
    h.step(angle=previous)
    h.pose['ground'] = _lift_ground(**changes)
    assert h.step(angle=angle, action=action) == 0


def test_rapid_lift_resets_on_deferred_distance_and_shares_one_wheel_cost_and_cap():
    h = Harness(pose_detector_version=2, rapid_lift_cost_per_second=1.,
                wheel_lift_throttle_cost_per_second=.8, air_balance_episode_cap=.15)
    h.pose['ground'] = _lift_ground()
    h.step(angle=10.)
    h.step(None, angle=25., confidence=0.)
    h.pose['ground'] = _lift_ground(terrain_slope_under_deg=0.)
    assert h.step(angle=40.) == 0
    assert h.step(angle=55.) == pytest.approx(-.125)
    assert h.step(angle=70.) == pytest.approx(-.025)
    assert h.info['air_balance_penalty_episode_total'] == pytest.approx(.15)
