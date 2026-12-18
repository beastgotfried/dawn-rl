"""Visual addends are tested with measured-value stubs, never images or devices."""
from copy import deepcopy
from dataclasses import FrozenInstanceError, fields
import json
from pathlib import Path

import pytest

from dawn_rl.race_vision import ProgressReward, RaceReading
from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper


class Estimator:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def __call__(self, pixels, *, known_gameplay):
        self.calls.append((pixels, known_gameplay))
        return self.result


class ConfirmedEvents:
    """Script only already-confirmed events; detector validation is separate."""
    def __init__(self, sequences=()):
        self.scheduled = set(sequences)
        self.reset_count = 0
        self.updates = []
        self.emitted = []

    def reset(self):
        self.reset_count += 1

    def update(self, fuel, **context):
        self.updates.append((fuel, context))
        sequence = context['sequence_id']
        if sequence in self.scheduled:
            self.scheduled.remove(sequence)
            event = {'timestamp': context['timestamp'], 'event_id': f'pickup-{sequence}'}
            self.emitted.append(event)
            return event
        return None


class Harness:
    def __init__(self, *, config=None, angle=100., events=()):
        self.fuel = Estimator({'accepted': True, 'fill_fraction': .3})
        self.pose = Estimator({'pose_accepted': True, 'body_angle_deg': angle})
        self.tracker = ConfirmedEvents(events)
        self.shaper = VisualRewardShaper(config or VisualRewardConfig(),
                                        fuel_estimator=self.fuel,
                                        pose_estimator=self.pose,
                                        refuel_tracker=self.tracker)
        self.pixels = object()
        self.t = -.125
        self.sequence = 0
        self.context = dict(state='gameplay', episode_id='episode-a', stream_epoch=1,
                            generation=1, invalidations=0, distance_m=100.)

    def step(self, *, dt=.125, **overrides):
        self.t += dt
        self.sequence += 1
        values = dict(self.context, timestamp=self.t, sequence_id=self.sequence)
        values.update(overrides)
        pixels = values.pop('pixels', self.pixels)
        return self.shaper.observe(pixels, **values)

    def steps(self, count, **kwargs):
        return [self.step(**kwargs) for _ in range(count)]


@pytest.mark.parametrize('angle', [-180., -100., -80., 0., 45., 60., 80., 100.])
def test_progress_on_tilted_hills_has_no_orientation_cost(angle):
    h = Harness(angle=angle)
    rewards = [h.step(distance_m=100 + i) for i in range(45)]
    assert rewards == [0.] * 45
    assert h.shaper.last_info['stall_penalty_episode_total'] == 0


@pytest.mark.parametrize('angle', [-79.999, -60., 0., 60., 79.999])
def test_no_bias_toward_zero_pitch_when_distance_is_unchanged(angle):
    h = Harness(angle=angle)
    assert h.steps(50) == [0.] * 50
    assert h.shaper.last_info['reward_stall'] == 0


@pytest.mark.parametrize('angle', [-180., -80., 80., 110.])
def test_stall_charges_only_elapsed_time_after_three_seconds(angle):
    h = Harness(angle=angle)
    assert h.steps(25) == [0.] * 25  # Inclusive observations from0 through3s.
    assert h.t == 3.
    assert h.step() == pytest.approx(-.05 * .125)
    assert h.step(dt=.25) == pytest.approx(-.05 * .25)
    assert h.shaper.last_info['stall_penalty_episode_total'] == pytest.approx(.05 * .375)
    assert h.shaper.last_info['near_vertical_stall_seconds'] == 3.375


def test_trophy_truck_penalizes_a_measured_bridge_stall_but_not_forward_progress():
    profile = Path(__file__).parents[1] / 'configs/hcr-live-10hz-trophy-truck-1711.json'
    config = VisualRewardConfig(**json.loads(profile.read_text())['visual_reward'])
    h = Harness(config=config)
    # The 580 m bridge trace has short groups of accepted angles between pose losses.
    angles = (162.5, 162.6, 163.0, 163.2, 162.5, 164.6, 164.8, 165.5)
    for i, angle in enumerate(angles):
        h.pose.result['body_angle_deg'] = angle
        assert h.step(dt=.1, distance_m=572 + i) == 0
    costs = []
    for angle in angles:
        h.pose.result['body_angle_deg'] = angle
        costs.append(h.step(dt=.1, distance_m=580))
    assert costs[:4] == [0.] * 4
    assert -config.stall_episode_cap <= sum(costs) < 0
    h.pose.result['pose_accepted'] = False
    assert h.step(dt=.1, distance_m=580) == 0


def test_grace_boundary_charges_fraction_of_interval_not_whole_interval():
    h = Harness(config=VisualRewardConfig(stall_grace_seconds=3.0625))
    assert h.steps(25) == [0.] * 25
    assert h.step() == pytest.approx(-.05 * .0625)
    assert h.step() == pytest.approx(-.05 * .125)


def test_stall_cap_is_shared_by_repeated_stalls_within_an_episode():
    h = Harness()
    costs = h.steps(401)
    assert sum(costs) == pytest.approx(-2.)
    assert all(cost <= 0 for cost in costs)
    assert h.shaper.last_info['stall_penalty_episode_total'] == pytest.approx(2.)
    h.pose.result['body_angle_deg'] = 0.
    assert h.step() == 0
    h.pose.result['body_angle_deg'] = 100.
    assert h.steps(40) == [0.] * 40
    h.context['episode_id'] = 'episode-b'
    assert h.steps(25) == [0.] * 25
    assert h.step() == pytest.approx(-.05 * .125)


def test_epoch_renewal_breaks_streak_but_does_not_renew_same_episode_cost_cap():
    h = Harness()
    assert sum(h.steps(401)) == pytest.approx(-2.)
    h.context['stream_epoch'] = 2
    assert h.steps(40) == [0.] * 40
    assert h.shaper.last_info['stall_penalty_episode_total'] == pytest.approx(2.)


def test_explicit_reset_starts_a_new_episode_budget_and_temporal_streak():
    h = Harness()
    assert sum(h.steps(401)) == pytest.approx(-2.)
    h.shaper.reset()
    assert h.shaper.last_info == {}
    assert h.steps(25) == [0.] * 25
    assert h.step() == pytest.approx(-.00625)
    assert h.shaper.last_info['stall_penalty_episode_total'] == pytest.approx(.00625)


@pytest.mark.parametrize('break_kind', [
    'upright_recovery', 'missing_pose', 'missing_distance', 'distance_forward',
    'distance_backward', 'deferred_distance', 'unconfident_state', 'no_pixels',
    'terminal', 'menu', 'paused', 'unknown',
])
def test_recovery_missing_evidence_and_state_changes_require_a_new_stall(break_kind):
    h = Harness()
    assert sum(h.steps(26)) == pytest.approx(-.00625)
    overrides = {}
    if break_kind == 'upright_recovery':
        h.pose.result['body_angle_deg'] = 60.
    elif break_kind == 'missing_pose':
        h.pose.result = {'pose_accepted': False, 'body_angle_deg': None}
    elif break_kind == 'missing_distance':
        overrides['distance_m'] = None
    elif break_kind == 'distance_forward':
        overrides['distance_m'] = 101.
    elif break_kind == 'distance_backward':
        overrides['distance_m'] = 99.
    elif break_kind == 'deferred_distance':
        overrides['progress_deferred'] = True
    elif break_kind == 'unconfident_state':
        overrides['state_confident'] = False
    elif break_kind == 'no_pixels':
        overrides['pixels'] = None
    else:
        overrides['state'] = break_kind
    assert h.step(**overrides) == 0
    h.pose.result = {'pose_accepted': True, 'body_angle_deg': 100.}
    assert h.steps(25) == [0.] * 25
    assert h.step() == pytest.approx(-.00625)


@pytest.mark.parametrize('context_key,new_value', [
    ('generation', 2), ('invalidations', 1), ('stream_epoch', 2),
    ('episode_id', 'episode-b'),
])
def test_context_boundaries_break_stall_and_reset_tracker(context_key, new_value):
    h = Harness()
    h.steps(24)
    resets_before = h.tracker.reset_count
    h.context[context_key] = new_value
    assert h.steps(25) == [0.] * 25
    assert h.tracker.reset_count > resets_before
    assert h.step() == pytest.approx(-.00625)


def test_gap_larger_than_bound_cannot_accrue_unobserved_stall_time():
    h = Harness()
    h.steps(26)
    assert h.step(dt=.250001) == 0
    # The gap observation starts a new streak; no accumulated gap time is paid.
    assert h.steps(23) == [0.] * 23
    assert h.step() == pytest.approx(0., abs=1e-12)
    assert h.step() == pytest.approx(-.00625)


@pytest.mark.parametrize('bad_kind', ['duplicate_sequence', 'reverse_sequence', 'duplicate_time',
                                      'reverse_time', 'nonfinite_time', 'missing_time',
                                      'boolean_time', 'boolean_sequence'])
def test_sequence_and_timestamp_discontinuities_break_existing_stall(bad_kind):
    h = Harness()
    h.steps(25)
    overrides = {
        'duplicate_sequence': {'sequence_id': h.sequence},
        'reverse_sequence': {'sequence_id': h.sequence - 1},
        'duplicate_time': {'timestamp': h.t},
        'reverse_time': {'timestamp': h.t - 1},
        'nonfinite_time': {'timestamp': float('nan')},
        'missing_time': {'timestamp': None},
        'boolean_time': {'timestamp': True},
        'boolean_sequence': {'sequence_id': True},
    }[bad_kind]
    assert h.step(**overrides) == 0
    assert h.steps(20) == [0.] * 20


def test_refuel_addend_is_paid_once_and_events_have_provenance():
    h = Harness(events=[3], angle=0.)
    rewards = h.steps(12)
    assert rewards == [0., 0., 1.] + [0.] * 9
    assert h.shaper.last_info['refuel_events_paid'] == 1
    assert h.tracker.emitted == [{'timestamp': .25, 'event_id': 'pickup-3'}]
    _, event_context = h.tracker.updates[2]
    assert event_context['episode_id'] == 'episode-a'
    assert event_context['stream_id'] == (1, 1, 0)
    assert event_context['stream_contiguous'] is True


def test_confirmed_refuel_waits_for_trusted_distance_then_is_paid_once():
    h = Harness(events=[2], angle=0.)
    assert h.step() == 0
    assert h.step(progress_deferred=True) == 0
    assert h.shaper.last_info['refuel_detected'] is True
    assert h.shaper.last_info['reward_refuel'] == 0
    assert h.shaper.last_info['visual_reward_suppressed'] == 'distance_deferred'
    assert h.step(distance_m=None) == 0
    assert h.step(distance_m=101.) == 1
    assert h.steps(3) == [0.] * 3
    assert h.shaper.last_info['refuel_events_paid'] == 1


@pytest.mark.parametrize('elapsed,payment', [(4., 1.), (4.125, 0.)])
def test_pending_refuel_has_bounded_four_second_lifetime(elapsed, payment):
    h = Harness(events=[2], angle=0.)
    h.step()
    assert h.step(progress_deferred=True) == 0
    steps_to_payment = round(elapsed / .125)
    assert h.steps(steps_to_payment - 1, progress_deferred=True) == [0.] * (steps_to_payment - 1)
    assert h.step() == payment
    assert h.step() == 0


@pytest.mark.parametrize('boundary', ['terminal', 'missing_pixels', 'unconfident_state',
                                      'generation', 'invalidations', 'stream_epoch',
                                      'episode_id', 'gap', 'reset'])
def test_pending_refuel_cannot_cross_context_or_observation_boundaries(boundary):
    h = Harness(events=[2], angle=0.)
    h.step()
    h.step(progress_deferred=True)
    if boundary == 'terminal':
        assert h.step(state='terminal') == 0
    elif boundary == 'missing_pixels':
        assert h.step(pixels=None) == 0
    elif boundary == 'unconfident_state':
        assert h.step(state_confident=False) == 0
    elif boundary == 'gap':
        assert h.step(dt=.5) == 0
    elif boundary == 'reset':
        h.shaper.reset()
    else:
        h.context[boundary] = 'episode-b' if boundary == 'episode_id' else 2
    assert h.steps(3) == [0.] * 3


def test_measurement_inputs_and_previous_diagnostics_are_not_mutated():
    h = Harness(events=[2])
    fuel_before, pose_before = deepcopy(h.fuel.result), deepcopy(h.pose.result)
    h.step()
    first_info = h.shaper.last_info
    first_copy = deepcopy(first_info)
    h.step()
    assert first_info == first_copy
    assert h.fuel.result == fuel_before
    assert h.pose.result == pose_before
    assert all(pixels is h.pixels and known for pixels, known in h.fuel.calls + h.pose.calls)


def test_visual_addends_leave_base_distance_and_terminal_reward_unchanged():
    h = Harness(events=[2], angle=60.)
    base = ProgressReward(distance_scale=.1, terminal_penalty=-5.)
    initial = RaceReading('gameplay', 100., 1.)
    base.reset(initial, 0.)
    assert h.step(distance_m=100.) == 0
    progress = base.advance(RaceReading('gameplay', 101., 1.), .125)
    base_state = deepcopy(vars(base))
    extra = h.step(distance_m=101.)
    assert progress == pytest.approx(.1)
    assert extra == 1
    assert progress + extra == pytest.approx(1.1)
    assert vars(base) == base_state
    terminal = base.advance(RaceReading('terminal', 101., 1., 'crash'), .25)
    assert terminal == -5
    assert h.step(state='terminal', distance_m=101.) == 0
    assert base.finished and base.distance_m == 101.


@pytest.mark.parametrize('estimator,bad_value', [
    ('fuel', float('nan')), ('fuel', float('inf')), ('fuel', -.1), ('fuel', 1.01),
    ('pose', float('nan')), ('pose', float('inf')), ('pose', -180.1), ('pose', 180.1),
])
def test_invalid_accepted_measurements_cannot_generate_rewards(estimator, bad_value):
    h = Harness()
    if estimator == 'fuel':
        h.fuel.result['fill_fraction'] = bad_value
    else:
        h.pose.result['body_angle_deg'] = bad_value
    with pytest.raises(ValueError, match='accepted .* measurement is invalid'):
        h.step()


@pytest.mark.parametrize('field_name', [field.name for field in fields(VisualRewardConfig)])
@pytest.mark.parametrize('invalid', [float('nan'), float('inf'), -1., True, '1', None])
def test_config_rejects_nonfinite_negative_boolean_and_nonnumeric(field_name, invalid):
    with pytest.raises(ValueError):
        VisualRewardConfig(**{field_name: invalid})


@pytest.mark.parametrize('settings', [
    {'near_vertical_degrees': 0}, {'near_vertical_degrees': 180.1},
    {'max_sample_gap_seconds': 0}, {'pending_refuel_seconds': 0},
])
def test_config_requires_usable_angular_and_time_bounds(settings):
    with pytest.raises(ValueError):
        VisualRewardConfig(**settings)


def test_zero_reward_terms_are_allowed_and_config_is_immutable():
    config = VisualRewardConfig(refuel_bonus=0, stall_cost_per_second=0,
                                stall_grace_seconds=0, stall_episode_cap=0)
    h = Harness(config=config, events=[2])
    assert h.steps(40) == [0.] * 40
    with pytest.raises(FrozenInstanceError):
        config.refuel_bonus = 2
