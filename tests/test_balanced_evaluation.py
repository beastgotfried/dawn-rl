"""Frozen probability matching must never produce a trainable rollout."""
import pytest
import torch

from dawn_rl import live_training as live
from test_hill_memory import make_learner
from test_v7_pipeline_upgrades import _FakeEnv
from test_visual_overlap import Clock, OverlapRace, SyntheticRace, trainer


def constant_policy(trainer, probabilities):
    with torch.no_grad():
        trainer.model.policy_head.weight.zero_()
        trainer.model.policy_head.bias.copy_(probabilities.log())


def test_frozen_matching_distributes_actions_without_rng_or_training_data(trainer):
    probabilities = torch.tensor([.2, .7, .1])
    constant_policy(trainer, probabilities)
    before = torch.get_rng_state()
    for race_type in (SyntheticRace, OverlapRace):
        clock = Clock()
        env = race_type(trainer, clock, length=20)
        result = live.evaluate_balanced(trainer, env, clock=clock)
        assert env.halted and result.metrics['episode_complete']
        assert result.metrics['action_selection_mode'] == 'balanced'
        assert not hasattr(result, 'batch') and not hasattr(result, 'completed_histories')
        assert torch.bincount(torch.tensor(env.actions)).tolist() == [4, 14, 2]
        for row, action in zip(result.transitions, env.actions, strict=True):
            assert row['action'] == action
            assert row['old_log_probability'] == pytest.approx(float(probabilities[action].log()), abs=1e-6)
        assert torch.equal(before, torch.get_rng_state())
    assert trainer.optimizer_steps == trainer.policy_version == 0
    clock = Clock()
    standard = live.collect_rollout(trainer, SyntheticRace(trainer, clock), clock=clock, deterministic=True)
    assert standard.batch.actions.tolist() == [1, 1, 1, 1]


def test_frozen_matching_resets_the_balance_and_never_publishes_hill_memory(monkeypatch):
    monkeypatch.setenv('DAWN_RL_INFERENCE_ENGINE', 'torch')
    learner = make_learner()
    constant_policy(learner, torch.ones(3) / 3)
    prior = learner.course_memory.export()
    env = _FakeEnv(learner.model.config, [7, 7])
    for _ in range(2):
        result = live.evaluate_balanced(learner, env, clock=lambda: env.t)
        assert [row['action'] for row in result.transitions] == [0, 1, 2, 0, 1, 2, 0]
        for prev, current in zip(result.transitions, result.transitions[1:]):
            assert current['decision_telemetry'][11 + prev['action']] == 1
    assert learner.course_memory.export() == prior and env.halted == 2


@pytest.mark.parametrize('bad', [
    {'game_state': 'unknown'}, {'history_valid_frames': 3},
    {'history_invalidations': 1}, {'observation_generation': 2},
    {'observation_captured_at': 0., 'max_frame_age_seconds': .04},
])
def test_bad_next_frame_cannot_reach_the_frozen_selector(bad, monkeypatch):
    monkeypatch.setenv('DAWN_RL_INFERENCE_ENGINE', 'torch')
    learner = make_learner()
    env = _FakeEnv(learner.model.config, [4])
    step = env.step
    calls = []

    def damaged(action):
        observation, reward, done, cut, info = step(action)
        return observation, reward, done, cut, {**info, **bad}

    env.step = damaged
    handle = learner.model.register_forward_hook(lambda *_: calls.append(True))
    try:
        with pytest.raises((live.CollectionError, live.LiveTimingError)):
            live.evaluate_balanced(learner, env, clock=lambda: env.t)
    finally:
        handle.remove()
    assert len(calls) == env.step_idx == env.halted == 1
    assert learner.course_memory.races == 0


def test_balanced_does_not_dispatch_after_inference_consumes_frame_budget(trainer, monkeypatch):
    clock = Clock()
    env = SyntheticRace(trainer, clock)
    env.reset = lambda: (env.observation(), dict(
        observation_captured_at=clock(), history_valid_frames=4, max_frame_age_seconds=.04))
    forward = live._forward

    def slow(*args):
        output = forward(*args)
        clock.now += .05
        return output

    monkeypatch.setattr(live, '_forward', slow)
    with pytest.raises(live.LiveTimingError):
        live.evaluate_balanced(trainer, env, clock=clock)
    assert env.halted and not env.actions


def test_frozen_matching_rejects_nonfinite_outputs_before_dispatch(trainer):
    clock = Clock()
    env = SyntheticRace(trainer, clock)
    with torch.no_grad():
        trainer.model.policy_head.bias[1] = torch.nan
    with pytest.raises(live.CollectionError):
        live.evaluate_balanced(trainer, env, clock=clock)
    assert env.halted and not env.actions
