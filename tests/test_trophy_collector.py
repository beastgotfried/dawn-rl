from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from dawn_rl.hud_policy import HudImpalaActorCritic
from dawn_rl.live_cli import read_configuration, _check_model_configuration
from dawn_rl.live_training import (BatchCollectionConfig, CollectorConfig, CollectionError,
                                   collect_rollout, collect_training_batch)
from dawn_rl.ppo import PPOConfig, PPOTrainer
from dawn_rl.telemetry import TELEMETRY_V10_DIM, TELEMETRY_V10_FEATURE_NAMES
from test_v7_pipeline_upgrades import _FakeEnv, _small_config


@pytest.fixture
def learner(monkeypatch):
    monkeypatch.setenv('DAWN_RL_INFERENCE_ENGINE', 'torch')
    cfg = replace(_small_config(telemetry_dim=TELEMETRY_V10_DIM), telemetry_window=4)
    model = HudImpalaActorCritic(cfg)
    with torch.no_grad():
        model.telemetry_encoder[-1].weight.normal_(std=.03)
    return PPOTrainer(model, PPOConfig(epochs=1, minibatch_size=4, kl_stop_mode='epoch_exact'))


def test_ppo_shuffles_complete_causal_windows_without_crossing_races(learner):
    env = _FakeEnv(learner.model.config, [6, 3])
    result = collect_training_batch(learner, env, BatchCollectionConfig(target_steps=8,
        max_episodes=2, finish_active_episode_max_steps=20), clock=lambda: env.t)
    assert result.metrics['terminal_episodes'] == 2
    batch = result.batch
    windows = batch.observations['telemetry']
    assert windows.shape == (9, 4, TELEMETRY_V10_DIM)
    assert torch.equal(windows[0], windows[6])
    assert windows[0, :-1].count_nonzero() == 0
    assert windows[0, -1, 11:14].count_nonzero() == 0
    for i in [1, 2, 3, 4, 5, 7, 8]:
        assert torch.equal(windows[i, :-1], windows[i-1, 1:])
        assert windows[i, -1, 11 + int(batch.actions[i-1])] == 1
    for i, row in enumerate(result.transitions):
        np.testing.assert_array_equal(windows[i, -1].numpy(), row['decision_telemetry'])
        assert row['telemetry_window_valid'] == min(row['episode_transition_index'] + 1, 4)
    result = learner.update(batch)
    assert result['pre_update_max_abs_behavior_log_probability_error'] < 1e-5
    assert result['unique_rows_optimized'] == 9


@pytest.mark.parametrize('bad', [{'history_invalidations': 3}, {'observation_generation': 2},
                                 {'episode_id': 3}, {'source_sequence_id': 1}, {'game_state': 'unknown'},
                                 {'history_frame_sequence_ids': [1, 1, 1, 2]}, {'history_valid_frames': 2}])
def test_no_recurrent_inference_after_discontinuity(learner, bad):
    env = _FakeEnv(learner.model.config, [3])
    step = env.step
    def corrupt(action):
        obs, reward, terminated, truncated, info = step(action)
        return obs, reward, terminated, truncated, {**info, **bad}
    env.step = corrupt
    seen = []
    hook = learner.model.register_forward_hook(lambda *_: seen.append(True))
    try:
        with pytest.raises(CollectionError):
            collect_rollout(learner, env, clock=lambda: env.t)
    finally:
        hook.remove()
    assert len(seen) == 1 and env.halted == 1


def test_truncation_uses_next_window_but_reset_discards_it(learner):
    env = _FakeEnv(learner.model.config, [5])
    seen = []
    hook = learner.model.register_forward_pre_hook(lambda _, args: seen.append(args[0]['telemetry'].clone()))
    try:
        for _ in range(2):
            result = collect_rollout(learner, env, CollectorConfig(max_steps=2), clock=lambda: env.t)
            assert result.batch.truncated[-1]
    finally:
        hook.remove()
    assert len(seen) == 6 and torch.equal(seen[0], seen[3])
    assert torch.equal(seen[2][0, :-1], seen[1][0, 1:])
    assert seen[2][0, -1, 11:14].sum() == 1


@pytest.mark.parametrize('window', [0, True, 65, 1.5, None])
def test_invalid_history_config_fails_before_device_contact(window):
    with pytest.raises(ValueError, match='window'):
        _check_model_configuration(dict(telemetry_dim=TELEMETRY_V10_DIM, telemetry_window=window))


def test_trophy_gru_profile_uses_existing_transport_and_new_perception():
    base = read_configuration(Path('configs/hcr-live-10hz-trophy-truck-1711.json'))
    profile = read_configuration(Path('configs/hcr-live-10hz-trophy-truck-gru.json'))
    assert profile['transport'] == base['transport'] and profile['timing'] == base['timing']
    assert profile['visual_reward']['pose_detector_version'] == profile['reward']['version'] == 2
    assert profile['model']['telemetry_dim'] == len(TELEMETRY_V10_FEATURE_NAMES)
    assert profile['model']['telemetry_window'] > 1
    assert profile['ppo']['kl_stop_mode'] == 'epoch_exact'
