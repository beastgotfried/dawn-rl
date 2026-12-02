"""Synthetic contract tests; these do not establish native driving performance."""
from dataclasses import replace
import hashlib
import json
import threading

import pytest
import torch

from dawn_rl import live_training
from dawn_rl.live_training import (
    BatchCollectionConfig, CollectedRollout, CollectionCancelled, CollectionError,
    CollectorConfig, TrainingLimits, collect_rollout, collect_training_batch, run_training,
)
from dawn_rl.ppo import PPOConfig, PPOTrainer, compute_gae
from test_live_training import FakeRace, trainer, limited_threads
from test_ppo import make_rollout


def test_default_training_api_does_not_blindly_retry_timing_failures(trainer, tmp_path):
    from test_live_training import TimingRace
    from dawn_rl.live_env import LiveTimingError
    env = TimingRace(trainer)
    assert TrainingLimits().max_collection_retries == 0
    with pytest.raises(LiveTimingError):
        run_training(trainer, env, tmp_path, batch_config=BatchCollectionConfig(target_steps=8))
    state = json.loads((tmp_path / 'status.json').read_text())
    assert state['collection_retries'] == state['updates_completed'] == 0
    assert env.resets == 1 and env.closed


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_batch_keeps_one_policy_and_explicit_race_boundaries(trainer):
    env = FakeRace(trainer, length=4)
    before = {key: value.clone() for key, value in trainer.model.state_dict().items()}
    batch = collect_training_batch(trainer, env, BatchCollectionConfig(target_steps=10))
    assert batch.batch.size == 10 and env.resets == env.halt_count == 3
    assert batch.batch.terminated.tolist() == [False, False, False, True] * 2 + [False, False]
    assert batch.batch.truncated.tolist() == [False] * 9 + [True]
    assert batch.metrics['episode_metrics'][-1]['termination_reason'] == 'rollout_limit'
    assert batch.metrics['metric_scope'] == 'multi_episode_batch'
    assert batch.metrics['terminal_episodes'] == 2 and batch.metrics['truncated_episodes'] == 1
    assert batch.metrics['behavior_policy_version'] == batch.batch.policy_version == 0
    assert 'episode_return' not in batch.metrics and 'max_distance_m' not in batch.metrics
    assert [row['index'] for row in batch.transitions] == list(range(10))
    assert [row['batch_episode_index'] for row in batch.transitions] == [0] * 4 + [1] * 4 + [2] * 2
    assert [row['episode_transition_index'] for row in batch.transitions] == [0, 1, 2, 3] * 2 + [0, 1]
    assert trainer.optimizer_steps == trainer.policy_version == 0
    assert all(torch.equal(value, before[key]) for key, value in trainer.model.state_dict().items())
    zero = torch.zeros(10)
    measured = replace(batch.batch, rewards=torch.arange(10.).add(1), values=zero, next_values=zero)
    advantages, _ = compute_gae(measured, PPOConfig(gamma=1, gae_lambda=1))
    assert advantages.tolist() == [10, 9, 7, 4, 26, 21, 15, 8, 19, 10]


def test_batch_episode_limit_is_explicit_and_never_reported_as_one_race(trainer):
    result = collect_training_batch(trainer, FakeRace(trainer, length=2),
                                    BatchCollectionConfig(target_steps=10, max_episodes=2))
    assert result.batch.size == 4
    assert result.metrics['batch_stop_reason'] == 'episode_limit'
    assert result.metrics['batch_target_reached'] is False
    assert [entry['episode_return'] for entry in result.metrics['episode_metrics']] == [2, 2]


def test_batch_raw_storage_cap_rejects_before_reset(trainer):
    env = FakeRace(trainer)
    with pytest.raises(ValueError, match='storage cap'):
        collect_training_batch(trainer, env, BatchCollectionConfig(max_observation_bytes=1))
    assert env.resets == env.halt_count == trainer.optimizer_steps == 0


def test_failed_second_episode_discards_first_completed_race_and_failed_partial(trainer, tmp_path):
    class FailedSecond(FakeRace):
        def step(self, action):
            if self.resets == 2 and self.index == 2:
                raise RuntimeError('source failure')
            return super().step(action)
    env = FailedSecond(trainer, length=4)
    with pytest.raises(RuntimeError, match='source failure') as failure:
        run_training(trainer, env, tmp_path, batch_config=BatchCollectionConfig(target_steps=10))
    assert trainer.optimizer_steps == trainer.policy_version == 0
    assert failure.value.discarded_steps == 6
    assert failure.value.collection_diagnostics['batch_completed_steps_discarded'] == 4
    state = json.loads((tmp_path / 'status.json').read_text())
    assert state['discarded_completed_steps'] == 6 and state['updates_completed'] == 0
    assert state['environment_closed'] and state['status'] == 'failed'
    assert not (tmp_path / 'checkpoint-latest.pt').exists()
    assert len(state['immutable_checkpoints']) == 1


@pytest.mark.parametrize('kind', ['cancel', 'deadline', 'policy'])
def test_between_episode_guard_discards_every_pending_segment(trainer, kind):
    stop = threading.Event()
    now = [0.]
    class BoundaryChange(FakeRace):
        def prepare_optimization(self):
            if kind == 'cancel':
                stop.set()
            elif kind == 'deadline':
                now[0] = 100.
            else:
                self.trainer.policy_version += 1
    env = BoundaryChange(trainer, length=4)
    error = CollectionError if kind == 'policy' else CollectionCancelled
    with pytest.raises(error) as failure:
        collect_training_batch(trainer, env, BatchCollectionConfig(target_steps=8, max_seconds=10),
                               stop_event=stop, clock=lambda: now[0])
    assert env.resets == env.halt_count == 1 and trainer.optimizer_steps == 0
    assert failure.value.discarded_steps == 4


def test_batch_rejects_missing_reset_boundary(trainer, monkeypatch):
    valid = collect_rollout(trainer, FakeRace(trainer, length=3))
    invalid = replace(valid.batch, terminated=torch.zeros(3, dtype=torch.bool))
    monkeypatch.setattr(live_training, 'collect_rollout', lambda *args, **kwargs:
                        CollectedRollout(invalid, valid.metrics, valid.transitions))
    with pytest.raises(CollectionError, match='boundary evidence') as failure:
        collect_training_batch(trainer, FakeRace(trainer), BatchCollectionConfig(target_steps=3))
    assert failure.value.discarded_steps == 3 and trainer.optimizer_steps == 0


def test_deterministic_collection_argmax_preserves_categorical_rng(trainer):
    env = FakeRace(trainer, length=4)
    with torch.inference_mode():
        expected = []
        for index in range(4):
            env.index = index
            tensors = {name: torch.from_numpy(value).unsqueeze(0) for name, value in env.observation().items()}
            expected.append(int(trainer.model(tensors)[0].argmax(dim=-1).item()))
    rng = torch.get_rng_state().clone()
    result = collect_rollout(trainer, env, deterministic=True)
    assert result.batch.actions.tolist() == expected
    assert torch.equal(rng, torch.get_rng_state())
    assert result.metrics['action_selection_mode'] == 'deterministic'


def test_batch_training_publishes_separate_races_and_immutable_policy_checkpoints(trainer, tmp_path):
    env = FakeRace(trainer, length=3)
    recorded = []
    def observe(owner, batch, metrics):
        assert env.halted and batch.size == 6
        recorded.append(metrics)
    trainer.observer = observe
    state = run_training(trainer, env, tmp_path, limits=TrainingLimits(max_updates=2),
                         batch_config=BatchCollectionConfig(target_steps=6))
    assert state['updates_completed'] == 2 and env.resets == 4
    assert len(recorded) == 2 and recorded[-1]['behavior_policy_version'] == 1
    assert all('episode_return' not in row for row in recorded)
    manifest = state['immutable_checkpoints']
    assert len(manifest) == 3
    for version, entry in enumerate(manifest):
        from pathlib import Path
        path = Path(entry['path'])
        assert path.name == f'checkpoint-policy-{version}.pt' and sha(path) == entry['sha256']
        assert entry['learner_counters']['policy_version'] == version
        restored = PPOTrainer.load_checkpoint(path, restore_rng=False)
        assert restored.policy_version == version
    assert sha(tmp_path / 'checkpoint-latest.pt') == manifest[-1]['sha256']
    assert sha(tmp_path / 'checkpoint-initial.pt') == manifest[0]['sha256']
    events = [json.loads(row) for row in (tmp_path / 'events.jsonl').read_text().splitlines()]
    episodes = [row for row in events if row['event'] == 'episode_collected']
    updates = [row for row in events if row['event'] == 'update_completed']
    assert len(episodes) == 4 and len(updates) == 2
    assert [row['behavior_policy_version'] for row in episodes] == [0, 0, 1, 1]
    assert all(row['max_distance_m'] == 3 and row['episode_return'] == 3 for row in episodes)
    assert [(row['behavior_policy_version'], row['policy_version']) for row in updates] == [(0, 1), (1, 2)]
    for index, row in enumerate(updates):
        assert row['behavior_checkpoint'] == manifest[index]
        assert row['completed_checkpoint'] == manifest[index+1]
        assert sum(row['optimizer_row_exposures']) == row['optimizer_exposures']
        assert len(row['optimizer_row_exposures']) == row['collected_steps']


def test_exclusive_checkpoint_publish_never_replaces_existing_file(trainer, tmp_path):
    destination = tmp_path / 'selected-policy.pt'
    trainer.save_checkpoint(destination, overwrite=False)
    original = sha(destination)
    trainer.update(make_rollout(trainer.model))
    with pytest.raises(FileExistsError):
        trainer.save_checkpoint(destination, overwrite=False)
    assert sha(destination) == original
    assert not list(tmp_path.glob('*.tmp'))


def test_immutable_checkpoint_failure_keeps_previous_complete_evidence(trainer, tmp_path, monkeypatch):
    original = trainer.save_checkpoint
    def failed_second(path, **kwargs):
        if trainer.policy_version == 2:
            raise OSError('synthetic disk failure')
        return original(path, **kwargs)
    monkeypatch.setattr(trainer, 'save_checkpoint', failed_second)
    with pytest.raises(OSError, match='synthetic disk failure'):
        run_training(trainer, FakeRace(trainer, length=3), tmp_path,
                     limits=TrainingLimits(max_updates=3),
                     batch_config=BatchCollectionConfig(target_steps=6))
    state = json.loads((tmp_path / 'status.json').read_text())
    assert state['updates_completed'] == state['learner_counters']['policy_version'] == 2
    assert state['durable_checkpoint']['learner_counters']['policy_version'] == 1
    assert state['durable_checkpoint']['sha256'] == sha(tmp_path / 'checkpoint-policy-1.pt')
    assert state['status'] == 'failed' and state['environment_closed']
    assert len(state['immutable_checkpoints']) == 2
    assert not (tmp_path / 'checkpoint-policy-2.pt').exists()


def test_zero_step_kl_attempt_preserves_distinct_counters_without_new_policy(trainer, tmp_path, monkeypatch):
    original = live_training.collect_training_batch
    trainer.config = replace(trainer.config, target_kl=.01)
    def rejected_behavior(*args, **kwargs):
        result = original(*args, **kwargs)
        return replace(result, batch=replace(result.batch, old_log_probs=result.batch.old_log_probs - 2.))
    monkeypatch.setattr(live_training, 'collect_training_batch', rejected_behavior)
    state = run_training(trainer, FakeRace(trainer, length=3), tmp_path,
                         limits=TrainingLimits(max_updates=2),
                         batch_config=BatchCollectionConfig(target_steps=6))
    assert state['updates_completed'] == 2 and state['training_started'] is False
    assert trainer.policy_version == trainer.optimizer_steps == 0
    assert trainer.rollouts_processed == 2
    assert len(state['immutable_checkpoints']) == 3
    assert (tmp_path / 'checkpoint-policy-0.pt').is_file()
    assert (tmp_path / 'checkpoint-policy-0-rollout-1.pt').is_file()
    assert (tmp_path / 'checkpoint-policy-0-rollout-2.pt').is_file()
    assert [entry['learner_counters']['policy_version'] for entry in state['immutable_checkpoints']] == [0, 0, 0]
    assert [entry['learner_counters']['rollouts_processed'] for entry in state['immutable_checkpoints']] == [0, 1, 2]


def test_latest_alias_failure_retains_new_complete_checkpoint(trainer, tmp_path, monkeypatch):
    original = live_training.os.link
    def fail_alias(source, destination, *args, **kwargs):
        if str(destination).endswith('.link') and trainer.policy_version > 0:
            raise OSError('synthetic alias failure')
        return original(source, destination, *args, **kwargs)
    monkeypatch.setattr(live_training.os, 'link', fail_alias)
    with pytest.raises(OSError, match='synthetic alias failure'):
        run_training(trainer, FakeRace(trainer, length=3), tmp_path,
                     limits=TrainingLimits(max_updates=2),
                     batch_config=BatchCollectionConfig(target_steps=6))
    state = json.loads((tmp_path / 'status.json').read_text())
    assert state['updates_completed'] == state['learner_counters']['policy_version'] == 1
    assert state['durable_checkpoint']['learner_counters']['policy_version'] == 1
    assert state['durable_checkpoint']['sha256'] == sha(tmp_path / 'checkpoint-policy-1.pt')
    assert len(state['immutable_checkpoints']) == 2 and state['environment_closed']
    assert not (tmp_path / 'checkpoint-latest.pt').exists()


def test_exact_categorical_kl_agrees_with_independent_before_after(trainer):
    batch = make_rollout(trainer.model)
    with torch.inference_mode():
        before = torch.log_softmax(trainer.model(batch.observations)[0], dim=-1)
    metrics = trainer.update(batch)
    with torch.inference_mode():
        after = torch.log_softmax(trainer.model(batch.observations)[0], dim=-1)
        expected = (before.exp() * (before - after)).sum(dim=-1).clamp_min(0)
    assert metrics['final_full_batch_exact_categorical_kl'] == pytest.approx(expected.mean().item(), abs=1e-8)
    assert metrics['final_full_batch_max_exact_categorical_kl'] == pytest.approx(expected.max().item(), abs=1e-8)
    assert metrics['pre_update_max_abs_behavior_log_probability_error'] < 1e-6
    assert metrics['exact_kl_reference'] == 'frozen_pre_update_policy'


def test_exact_kl_reference_does_not_claim_forged_old_logs_are_behavior(trainer):
    batch = make_rollout(trainer.model)
    trainer.config = replace(trainer.config, target_kl=.01)
    batch = replace(batch, old_log_probs=batch.old_log_probs - 2.)
    metrics = trainer.update(batch)
    assert metrics['updated'] is False
    assert metrics['pre_update_max_abs_behavior_log_probability_error'] == pytest.approx(2.)
    assert metrics['final_full_batch_approx_kl'] > 1.
    assert metrics['final_full_batch_exact_categorical_kl'] == pytest.approx(0., abs=1e-7)


def test_final_exact_kl_diagnostic_failure_rolls_back_update(trainer, monkeypatch):
    batch = make_rollout(trainer.model)
    before = {name: value.clone() for name, value in trainer.model.state_dict().items()}
    shuffle = trainer.shuffle_generator.get_state().clone()
    original = trainer.model.forward
    calls = [0]
    def failed_final(images):
        calls[0] += 1
        logits, values = original(images)
        # 8-row batch: preupdate forward, accepted optimization, final diagnostic.
        if calls[0] == 3:
            logits = torch.full_like(logits, float('nan'))
        return logits, values
    monkeypatch.setattr(trainer.model, 'forward', failed_final)
    with pytest.raises((FloatingPointError, ValueError)):
        trainer.update(batch)
    assert trainer.optimizer_steps == trainer.policy_version == trainer.transitions_processed == 0
    assert trainer.optimizer.state_dict()['state'] == {}
    assert torch.equal(shuffle, trainer.shuffle_generator.get_state())
    assert all(torch.equal(before[name], value) for name, value in trainer.model.state_dict().items())
    assert not trainer.model.training
