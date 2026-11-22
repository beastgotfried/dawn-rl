"""Synthetic integration contracts only: no live device, archived image, or detector run."""
from collections import deque
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
from dawn_rl.live_cli import read_configuration
from dawn_rl.live_env import LiveEnvConfig, LiveRaceEnv, RaceControls, RaceSnapshot, TerminalBeforeDispatch
from dawn_rl.live_training import (CollectionError, CollectorConfig, _audit_visual_reward,
                                   _extend_terminal, collect_rollout)
from dawn_rl.ppo import PPOConfig, PPOTrainer
from dawn_rl.race_vision import ProgressReward, RaceReading
from dawn_rl.realtime import TimingConfig
from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper


EVENT_FIELDS = ('refuel_event_timestamp', 'refuel_minimum_increase',
                'refuel_confirmation_samples', 'refuel_confirmation_seconds',
                'refuel_source_sequence_id')
COMPONENTS = ('reward_progress', 'reward_terminal', 'reward_refuel', 'reward_stall')


class EventTracker:
    def __init__(self, event_sequence=None):
        self.event_sequence = event_sequence
        self.resets = 0
        self.events = []

    def reset(self):
        self.resets += 1

    def update(self, fuel, **context):
        if context['sequence_id'] == self.event_sequence:
            self.event_sequence = None
            event = {'timestamp': context['timestamp'], 'sequence_id': context['sequence_id'],
                     'minimum_sustained_increase': .25, 'confirmation_samples': 3,
                     'confirmation_seconds': .2}
            self.events.append(event)
            return event
        return None


def shaper(*, event_sequence=None, angle=100.):
    fuel = lambda pixels, **kwargs: {'accepted': True, 'fill_fraction': .6}
    pose = lambda pixels, **kwargs: {'pose_accepted': True, 'body_angle_deg': angle}
    return VisualRewardShaper(VisualRewardConfig(), fuel_estimator=fuel,
                              pose_estimator=pose, refuel_tracker=EventTracker(event_sequence))


def sample(sequence, *, distance=100., state='gameplay', confidence=1., pixels=None):
    return RaceSnapshot(images={'screen': np.zeros((1, 2, 2), dtype=np.uint8)},
                        reading=RaceReading(state, distance, confidence,
                                            'crash' if state == 'terminal' else None,
                                            state_confidence=1.),
                        captured_at=sequence * .125, received_at=sequence * .125,
                        sequence_id=sequence, generation=1, valid_frames=4,
                        published_at=sequence * .125, diagnostic_pixels=pixels)


def bare_env(visual=None):
    env = LiveRaceEnv.__new__(LiveRaceEnv)
    env.reward = ProgressReward(distance_scale=.1, terminal_penalty=-5., missing_grace_seconds=4.)
    env.reward.reset(RaceReading('gameplay', 100., 1.), 0.)
    env.visual_reward = visual
    env._episode = 1
    env._stream_epoch = 1
    env._closing = False
    env._stream_retired = False
    env._clock_renewal_pending = False
    env.timing = TimingConfig()
    return env


def test_live_environment_preserves_deferred_zero_and_later_pays_refuel_plus_real_progress():
    visual = shaper(event_sequence=2)
    env = bare_env(visual)
    pixels = np.zeros((2, 2, 3), dtype=np.uint8)
    first = sample(1, distance=None, confidence=0., pixels=pixels)
    second = sample(2, distance=None, confidence=0., pixels=pixels)
    assert env._advance_reward(first) == 0
    assert env._advance_reward(second) == 0
    info = env._reward_info(second)
    assert info['reward_deferred'] is True
    assert info['distance_m'] is None
    assert all(info[name] == 0 for name in COMPONENTS)
    assert info['refuel_detected'] is True
    event_values = {name: info[name] for name in EVENT_FIELDS}
    recovered = sample(3, distance=102., pixels=pixels)
    assert env._advance_reward(recovered) == pytest.approx(1.2)
    info = env._reward_info(recovered)
    assert info['reward_progress'] == pytest.approx(.2)
    assert info['reward_refuel'] == 1
    assert info['reward_deferred'] is False
    assert info['refuel_detected'] is False  # Payment and detection are distinct frames.
    assert {name: info[name] for name in EVENT_FIELDS} == event_values
    audited = {}
    _audit_visual_reward(audited, info, 1.2)
    assert audited['refuel_source_sequence_id'] == 2
    terminal = sample(4, distance=None, state='terminal', confidence=0., pixels=pixels)
    assert env._advance_reward(terminal) == -5
    info = env._reward_info(terminal)
    assert [info[name] for name in COMPONENTS] == [0., -5., 0., 0.]
    assert env.reward.distance_m == 102. and env.reward.finished


def test_live_environment_stall_addend_has_separate_base_accounting():
    env = bare_env(shaper())
    pixels = np.zeros((2, 2, 3), dtype=np.uint8)
    rewards = [env._advance_reward(sample(i, pixels=pixels)) for i in range(1, 34)]
    assert sum(rewards) == pytest.approx(-.05)
    info = env._reward_info(sample(33, pixels=pixels))
    assert info['reward_progress'] == info['reward_terminal'] == info['reward_refuel'] == 0
    assert info['reward_stall'] == pytest.approx(-.00625)
    assert info['stall_penalty_episode_total'] == pytest.approx(.05)
    assert env.reward.distance_m == 100.


def test_live_environment_without_visual_option_has_exact_legacy_reward_and_info():
    env = bare_env()
    frame = sample(1, distance=103.)
    assert env._advance_reward(frame) == pytest.approx(.3)
    assert all(name not in env._reward_info(frame) for name in COMPONENTS)
    assert env._advance_reward(sample(2, state='terminal', distance=None, confidence=0.)) == -5


def test_verified_environment_reset_clears_visual_event_and_stall_state(monkeypatch):
    from dawn_rl import live_env as module
    visual = shaper()
    env = bare_env(visual)
    pixels = np.zeros((2, 2, 3), dtype=np.uint8)
    for i in range(1, 34):
        env._advance_reward(sample(i, pixels=pixels))
    assert visual.last_info['stall_penalty_episode_total'] > 0
    resets = visual.refuel_tracker.resets
    menu = sample(34, state='menu', distance=None)
    gameplay = sample(35, distance=0., pixels=pixels)
    env._closed = False
    env.config = LiveEnvConfig()
    env.controls = RaceControls()
    env._transport_factory = None
    env._actions = deque()
    env._release = lambda: None
    env._fresh = lambda *args, **kwargs: None
    env._menu_tap = lambda point, current: gameplay
    env.capture = SimpleNamespace(invalidate=lambda: None, latest=lambda **kwargs: menu,
                                  reset_metrics=lambda: None)
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: 10.))
    observation, info = env.reset()
    assert observation['screen'].shape == (1, 2, 2)
    assert info['episode_id'] == 2
    assert env.reward.distance_m == 0.
    assert visual.refuel_tracker.resets > resets
    assert visual.last_info == {}
    assert env._visual_reward_info == {}


def component_info(**overrides):
    result = dict(reward_progress=.1, reward_terminal=0., reward_refuel=0., reward_stall=0.,
                  fuel_fraction=.6, body_angle_deg=100., near_vertical_stall_seconds=0.,
                  stall_penalty_episode_total=0., refuel_events_paid=0, visual_measurement_ms=2.,
                  refuel_detected=False, visual_reward_suppressed=None,
                  refuel_event_timestamp=None, refuel_minimum_increase=None,
                  refuel_confirmation_samples=None, refuel_confirmation_seconds=None,
                  refuel_source_sequence_id=None, reward_deferred=False,
                  reward_deferred_seconds=0.)
    result.update(overrides)
    return result


def refuel_info(**overrides):
    info = component_info(reward_refuel=1., refuel_detected=True, refuel_events_paid=1,
                          refuel_event_timestamp=100., refuel_minimum_increase=.25,
                          refuel_confirmation_samples=3, refuel_confirmation_seconds=.2,
                          refuel_source_sequence_id=2)
    info.update(overrides)
    return info


def test_accounting_requires_every_component_and_exact_total():
    info = component_info(reward_stall=-.01, near_vertical_stall_seconds=3.2,
                          stall_penalty_episode_total=.01, distance_m=100.)
    audit = {}
    _audit_visual_reward(audit, info, .09)
    assert sum(audit[name] for name in COMPONENTS) == pytest.approx(.09)
    missing = dict(info)
    missing.pop('reward_terminal')
    with pytest.raises(CollectionError):
        _audit_visual_reward({}, missing, .09)
    with pytest.raises(CollectionError):
        _audit_visual_reward({}, info, .1)


@pytest.mark.parametrize('component,value', [('reward_refuel', -1.), ('reward_stall', .1),
                                            ('reward_terminal', 5.), ('reward_progress', float('nan'))])
def test_finite_total_cannot_hide_invalid_reward_components(component, value):
    info = component_info(**{component: value})
    with pytest.raises((CollectionError, ValueError)):
        _audit_visual_reward({}, info, sum(info[name] for name in COMPONENTS))


def test_deferred_zero_cannot_hide_cancelling_visual_components():
    info = refuel_info(reward_progress=-1., reward_deferred=True,
                       reward_deferred_seconds=.125, distance_m=None,
                       visual_reward_suppressed='distance_deferred')
    with pytest.raises(CollectionError):
        _audit_visual_reward({}, info, 0.)


def test_positive_refuel_without_confirmation_provenance_is_rejected():
    info = component_info(reward_refuel=1., refuel_events_paid=1)
    with pytest.raises(CollectionError):
        _audit_visual_reward({}, info, 1.1)


@pytest.mark.parametrize('missing', EVENT_FIELDS)
def test_paid_refuel_requires_all_event_evidence(missing):
    info = refuel_info()
    info[missing] = None
    with pytest.raises(CollectionError):
        _audit_visual_reward({}, info, 1.1)


@pytest.mark.parametrize('missing', [
    {'body_angle_deg': None}, {'distance_m': None},
    {'body_angle_deg': float('inf')}, {'distance_m': float('nan')},
    {'near_vertical_stall_seconds': 0.}, {'stall_penalty_episode_total': 0.},
    {'stall_penalty_episode_total': .005},
])
def test_paid_stall_requires_measured_supporting_evidence(missing):
    info = component_info(reward_progress=0., reward_stall=-.01,
                          near_vertical_stall_seconds=3.2,
                          stall_penalty_episode_total=.01, distance_m=100.)
    info.update(missing)
    with pytest.raises((CollectionError, ValueError)):
        _audit_visual_reward({}, info, -.01)


@pytest.mark.parametrize('visual_term', ['refuel', 'stall'])
def test_ineligible_frame_cannot_pay_visual_terms_despite_other_evidence(visual_term):
    if visual_term == 'refuel':
        info = refuel_info(visual_reward_suppressed='ineligible_frame')
    else:
        info = component_info(reward_stall=-.01, near_vertical_stall_seconds=3.2,
                              stall_penalty_episode_total=.01, distance_m=100.,
                              visual_reward_suppressed='ineligible_frame')
    with pytest.raises(CollectionError):
        _audit_visual_reward({}, info, sum(info[name] for name in COMPONENTS))


@pytest.mark.parametrize('counter', ['stall_penalty_episode_total', 'refuel_events_paid'])
def test_cumulative_visual_reward_counters_cannot_be_negative(counter):
    info = component_info(**{counter: -1.})
    with pytest.raises(CollectionError):
        _audit_visual_reward({}, info, .1)


def late_terminal_case():
    previous = dict(observation_captured_at=100., source_sequence_id=2, observation_generation=1,
                    history_invalidations=0, history_valid_frames=4, episode_id=1,
                    stream_epoch=1, distance_m=100., game_state='gameplay')
    measured = refuel_info(reward_stall=-.005, near_vertical_stall_seconds=3.1,
                           stall_penalty_episode_total=.005)
    audit = dict(measured, reward=1.095)
    row = dict(rewards=1.095, next_values=.4, terminated=False, truncated=False, audit=audit)
    following = dict(previous, observation_captured_at=100.125, source_sequence_id=3,
                     observation_generation=2, history_valid_frames=0, distance_m=None,
                     raw_distance_m=None, distance_confidence=0., game_state='terminal',
                     **component_info(reward_progress=0., reward_terminal=-5., body_angle_deg=None,
                                      fuel_fraction=None, refuel_events_paid=1,
                                      stall_penalty_episode_total=.005,
                                      visual_reward_suppressed='ineligible_frame'))
    return row, previous, TerminalBeforeDispatch(-5., following)


def test_late_terminal_preserves_prior_components_and_refuel_event_evidence():
    row, previous, extension = late_terminal_case()
    old_audit = deepcopy(row['audit'])
    result = _extend_terminal(row, previous, extension)
    assert result is extension.info
    assert row['rewards'] == pytest.approx(-3.905)
    assert row['next_values'] == 0. and row['terminated'] is True
    assert [row['audit'][name] for name in COMPONENTS] == pytest.approx([.1, -5., 1., -.005])
    assert row['audit']['refuel_detected'] is True
    assert {name: row['audit'][name] for name in EVENT_FIELDS} == {name: old_audit[name] for name in EVENT_FIELDS}
    assert sum(row['audit'][name] for name in COMPONENTS) == pytest.approx(row['rewards'])


def test_invalid_late_terminal_accounting_does_not_partially_mutate_prior_row():
    row, previous, extension = late_terminal_case()
    before = deepcopy(row)
    extension.info['reward_terminal'] = -4.
    with pytest.raises(CollectionError):
        _extend_terminal(row, previous, extension)
    assert row == before


@pytest.fixture(scope='module')
def small_trainer():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    torch.manual_seed(17)
    model = HudImpalaActorCritic(HudPolicyConfig(
        image_height=16, image_width=32, depths=(4, 8, 8), embedding_dim=32,
        hidden_dim=16, hud_embedding_dim=8, fuel_height=8, fuel_width=32,
        rpm_height=16, rpm_width=16))
    yield PPOTrainer(model, PPOConfig(epochs=1, minibatch_size=8, target_kl=None))
    torch.set_num_threads(previous_threads)


class SyntheticCollection:
    def __init__(self, trainer, *, modes=('visual', 'visual'), late_terminal=False):
        self.trainer = trainer
        self.modes = modes
        self.late_terminal = late_terminal
        self.now = 100.
        self.index = 0
        self.halted = False
        self.actions = []

    def observation(self):
        return {name: np.zeros(shape, dtype=np.uint8)
                for name, shape in self.trainer.model.config.observation_shapes.items()}

    def metadata(self, *, terminal=False):
        return dict(observation_captured_at=self.now, source_sequence_id=self.index + 1,
                    observation_generation=2 if terminal else 1,
                    history_invalidations=0, history_valid_frames=0 if terminal else 4,
                    episode_id=1, stream_epoch=1, game_state='terminal' if terminal else 'gameplay',
                    distance_m=None if terminal else 100. + self.index,
                    reward_deferred=False, reward_deferred_seconds=0.)

    def reset(self):
        return self.observation(), self.metadata()

    def step(self, action):
        self.index += 1
        self.now += .125
        if self.late_terminal and self.index == 2:
            info = self.metadata(terminal=True)
            info.update(component_info(reward_progress=0., reward_terminal=-5.,
                                       body_angle_deg=None, fuel_fraction=None,
                                       refuel_events_paid=1, visual_reward_suppressed='ineligible_frame'))
            raise TerminalBeforeDispatch(-5., info)
        self.actions.append(action)
        info = self.metadata()
        info.update(action_accepted=True, executed_action=int(action),
                    action_source_sequence_id=self.index)
        reward = .1
        if self.modes[self.index - 1] == 'visual':
            visual = refuel_info(refuel_event_timestamp=self.now) if self.index == 1 else component_info()
            info.update(visual)
            reward = sum(info[name] for name in COMPONENTS)
        done = self.index == len(self.modes) and not self.late_terminal
        return self.observation(), reward, done, False, info

    def halt(self):
        self.halted = True


def test_collection_metrics_match_preserved_terminal_extended_component_totals(small_trainer):
    env = SyntheticCollection(small_trainer, late_terminal=True)
    result = collect_rollout(small_trainer, env, CollectorConfig(max_steps=4), clock=lambda: env.now)
    assert env.halted and len(env.actions) == result.batch.size == 1
    assert result.metrics['episode_return'] == pytest.approx(-3.9)
    assert [result.metrics[name] for name in COMPONENTS] == pytest.approx([.1, -5., 1., 0.])
    assert result.metrics['refuel_events_detected'] == 1
    assert result.transitions[0]['refuel_source_sequence_id'] == 2
    assert result.transitions[0]['refuel_event_timestamp'] == 100.125


@pytest.mark.parametrize('modes', [('visual', 'legacy'), ('legacy', 'visual')])
def test_collection_rejects_reward_accounting_mode_changes(small_trainer, modes):
    env = SyntheticCollection(small_trainer, modes=modes)
    with pytest.raises(CollectionError):
        collect_rollout(small_trainer, env, CollectorConfig(max_steps=4), clock=lambda: env.now)
    assert env.halted


def test_all_legacy_collection_remains_supported(small_trainer):
    env = SyntheticCollection(small_trainer, modes=('legacy', 'legacy'))
    result = collect_rollout(small_trainer, env, CollectorConfig(max_steps=4), clock=lambda: env.now)
    assert result.metrics['episode_return'] == pytest.approx(.2)
    assert all(name not in result.metrics for name in COMPONENTS)


def test_cli_configuration_accepts_optional_visual_terms_and_keeps_legacy_default(tmp_path, monkeypatch):
    from dawn_rl import emulator_stream
    monkeypatch.setattr(emulator_stream, 'EmulatorStreamTransport',
                        lambda *args, **kwargs: pytest.fail('configuration parsing cannot contact a device'))
    payload = json.loads(Path('configs/hcr-live.json').read_text())
    payload.pop('visual_reward', None)
    path = tmp_path / 'configuration.json'
    path.write_text(json.dumps(payload))
    legacy = read_configuration(path)
    assert 'visual_reward' not in legacy
    before = deepcopy(legacy)
    payload['visual_reward'] = asdict(VisualRewardConfig())
    path.write_text(json.dumps(payload))
    optional = read_configuration(path)
    assert optional['visual_reward']['near_vertical_degrees'] == 80.
    optional.pop('visual_reward')
    assert optional == before


@pytest.mark.parametrize('value', [{'near_vertical_degrees': 0}, {'refuel_bonus': -1},
                                   {'unknown_term': 1}, None, []])
def test_cli_rejects_invalid_optional_visual_configuration(tmp_path, value):
    payload = json.loads(Path('configs/hcr-live.json').read_text())
    payload['visual_reward'] = value
    path = tmp_path / 'configuration.json'
    path.write_text(json.dumps(payload))
    with pytest.raises((ValueError, TypeError)):
        read_configuration(path)
