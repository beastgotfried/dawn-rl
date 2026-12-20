from dataclasses import replace

import pytest
import torch

from dawn_rl.hill_memory import (COURSE, CourseMemory, HillHistory, MEMORY_DIM, MEMORY_NAMES)
from dawn_rl.hud_policy import HudImpalaActorCritic
from dawn_rl.live_training import (CollectorConfig, TrainingLimits, collect_rollout, run_training)
from dawn_rl.ppo import PPOConfig, PPOTrainer
from dawn_rl.telemetry import TELEMETRY_V10_DIM
from test_v7_pipeline_upgrades import _FakeEnv, _small_config


def info(i, d, **changes):
    return dict(observation_captured_at=i / 10, distance_m=d, **changes)


def fields(x):
    return dict(zip(MEMORY_NAMES, x, strict=True))


def test_approach_window_lasts_six_seconds_without_inventing_movement_on_ocr_loss():
    recent = HillHistory(CourseMemory())
    for i in range(71):
        x = recent.observe(info(i, min(i, 50)), 1)
    f = fields(x)
    assert f['window_seconds'] == pytest.approx(1)
    assert f['window_speed'] == pytest.approx((50-10)/6/20)
    assert f['window_accel_fraction'] == 1
    assert f['speed_loss'] > 0
    assert not any(recent.observe(info(71, None, reward_deferred=True), 2))
    assert fields(recent.observe(info(72, 50), 0))['window_seconds'] == 0


def test_persistent_previous_approach_and_aggregate_survive_reload_but_live_state_resets():
    first = CourseMemory()
    history = HillHistory(first)
    for i in range(41):
        history.observe(info(i, i, ground_valid=True, terrain_slope_under_deg=22.), 1)
    history.observe(info(41, 40, driving_stall_reason='uphill_rollback'), 1)
    assert first.races == 0
    updated = first.with_episode(history)
    assert first.races == 0 and updated.races == 1
    second = CourseMemory.restore(updated.export())
    obs = fields(HillHistory(second).observe(info(0, 20), None))
    assert obs['window_seconds'] == 0
    assert obs['previous_speed'] == pytest.approx(.5)
    assert obs['previous_accel_fraction'] == 1
    assert obs['pass_fraction'] == 1
    assert obs['ahead_risk'] == 1
    assert fields(HillHistory(second).observe(info(1, 41), None))['rollback_fraction'] == 1
    assert not any(HillHistory(second).observe(info(2, None, reward_deferred=True), None))
    again = HillHistory(second)
    for i in range(61):
        again.observe(info(i, i), 0)
    third = second.with_episode(again)
    f = fields(HillHistory(third).observe(info(0, 41), None))
    assert f['previous_accel_fraction'] == 0 and f['pass_fraction'] == .5
    assert f['rollback_fraction'] == .5
    assert not fields(HillHistory(third).observe(info(1, 5000), None))['section_known']


@pytest.mark.parametrize('bad', [{'course': 'different'}, {'races': -1}, {'sections': {'0': [float('nan')]}},
                                 {'version': True}, {'sections': {'100000000': []}}])
def test_checkpoint_rejects_bad_course_memory(bad):
    with pytest.raises(ValueError):
        CourseMemory.restore({**CourseMemory().export(), **bad})


def test_lift_under_throttle_marks_the_approach_even_if_the_truck_passes_the_section():
    course = CourseMemory()
    episode = HillHistory(course)
    for i in range(41):
        episode.observe(info(i, i, body_angle_deg=56., single_wheel_contact=True,
                             wheel_lift_throttle_penalty=.04 if i == 30 else 0.), 1)
    replay = HillHistory(course.with_episode(episode))
    assert fields(replay.observe(info(0, 0), None))['ahead_risk'] == 1
    at_hill = fields(replay.observe(info(1, 21), 1))
    assert at_hill['pass_fraction'] == at_hill['previous_trouble'] == 1
    assert at_hill['rollback_fraction'] == 0


def make_learner():
    cfg = replace(_small_config(telemetry_dim=MEMORY_DIM), telemetry_window=4, course_memory=COURSE)
    return PPOTrainer(HudImpalaActorCritic(cfg), PPOConfig(epochs=1, minibatch_size=4, target_kl=None))


def test_only_completed_training_commits_memory_and_next_process_reads_it(tmp_path, monkeypatch):
    monkeypatch.setenv('DAWN_RL_INFERENCE_ENGINE', 'torch')
    trainer = make_learner()
    env = _FakeEnv(trainer.model.config, [6])
    assert collect_rollout(trainer, env, deterministic=True, clock=lambda: env.t).metrics['episode_complete']
    assert trainer.course_memory.races == 0
    run_training(trainer, env, tmp_path / 'cut', limits=TrainingLimits(max_updates=1),
                 collector_config=CollectorConfig(max_steps=2), clock=lambda: env.t)
    assert trainer.course_memory.races == 0
    run_training(trainer, env, tmp_path / 'full', limits=TrainingLimits(max_updates=1), clock=lambda: env.t)
    assert trainer.course_memory.races == 1
    path = tmp_path / 'full/checkpoint-latest.pt'
    resumed = PPOTrainer.load_checkpoint(path)
    assert resumed.course_memory.export() == trainer.course_memory.export()
    race = collect_rollout(resumed, env, clock=lambda: env.t)
    assert race.metrics['memory_hits'] == race.batch.size
    assert race.batch.observations['telemetry'][0, :-1].count_nonzero() == 0
    assert race.transitions[0]['decision_telemetry'][TELEMETRY_V10_DIM + MEMORY_NAMES.index('section_known')] == 1
    assert resumed.course_memory.races == 1
    bad = torch.load(path, weights_only=True)
    del bad['course_memory']
    torch.save(bad, tmp_path / 'bad.pt')
    with pytest.raises(ValueError, match='memory'):
        PPOTrainer.load_checkpoint(tmp_path / 'bad.pt')


def test_gru_widening_preserves_nonzero_policy_and_adam_moments(tmp_path, monkeypatch):
    monkeypatch.setenv('DAWN_RL_INFERENCE_ENGINE', 'torch')
    old_cfg = replace(_small_config(telemetry_dim=TELEMETRY_V10_DIM), telemetry_window=4)
    old = PPOTrainer(HudImpalaActorCritic(old_cfg), PPOConfig(epochs=2, minibatch_size=3, target_kl=None))
    env = _FakeEnv(old_cfg, [7])
    batch = collect_rollout(old, env, clock=lambda: env.t).batch
    old.update(batch)
    path = old.save_checkpoint(tmp_path/'old.pt')
    saved_rng = torch.get_rng_state()
    torch.manual_seed(1234)
    new = PPOTrainer.upgrade_checkpoint_for_telemetry(path, telemetry_dim=MEMORY_DIM, telemetry_hidden_dim=16,
                                                      telemetry_window=4, course_memory=COURSE)
    assert torch.equal(torch.get_rng_state(), saved_rng)
    obs = batch.observations
    wide = {**obs, 'telemetry': torch.cat((obs['telemetry'], torch.randn(7, 4, len(MEMORY_NAMES))), dim=-1)}
    for a, b in zip(old.model(obs), new.model(wide)):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    for name in ['telemetry_gru.weight_ih_l0', 'telemetry_encoder.0.weight']:
        x, y = [t.optimizer.state[dict(t.model.named_parameters())[name]] for t in (old, new)]
        for k in ('exp_avg','exp_avg_sq'):
            assert x[k].abs().sum() > 0
            assert torch.equal(x[k], y[k][:,:x[k].shape[1]])
            assert y[k][:,x[k].shape[1]:].count_nonzero() == 0
    assert new.optimizer_steps == old.optimizer_steps and new.course_memory.races == 0
