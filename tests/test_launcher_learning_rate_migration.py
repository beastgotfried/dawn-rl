"""Launcher admission contracts for an explicit learning-rate-only migration."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('lr_migration_launcher', ROOT / 'scripts/hcr_monitor/launch_recovered_training.py')
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


def state(*, updated=True, steps=1, policy=1, rows=8, kl=None):
    value = {'event': 'update_completed', 'updated': updated,
             'optimizer_steps': steps, 'total_optimizer_steps': steps,
             'policy_version': policy, 'rollout_steps': rows}
    if kl is not None:
        value['early_stop_kl'] = kl
    return value


def base_state(updates, *, transitions=None, initial_policy=0, initial_optimizer=0):
    transitions = sum(row['rollout_steps'] for row in updates) if transitions is None else transitions
    changed = sum(row['updated'] is True for row in updates)
    return {'updates_completed': len(updates), 'transitions_collected': transitions,
            'initial_counters': {'policy_version': initial_policy, 'optimizer_steps': initial_optimizer,
                                 'rollouts_processed': 0, 'transitions_processed': 0},
            'learner_counters': {'policy_version': initial_policy + changed,
                                 'optimizer_steps': updates[-1]['total_optimizer_steps'],
                                 'rollouts_processed': len(updates),
                                 'transitions_processed': transitions},
            'durable_checkpoint': {'learner_counters': {
                'policy_version': initial_policy + changed,
                'optimizer_steps': updates[-1]['total_optimizer_steps'],
                'rollouts_processed': len(updates),
                'transitions_processed': transitions}}}


def test_zero_step_kl_rejection_is_a_completed_attempt_without_policy_change():
    updates = [state(updated=False, steps=0, policy=0, kl=.021),
               state(updated=True, steps=1, policy=1)]
    result = launcher._validate_completed_update_sequence(base_state(updates), updates)
    assert result == {'completed_attempts': 2, 'changed_policies': 1, 'zero_step_kl_rejections': 1}


@pytest.mark.parametrize('bad', [
    [state(updated=False, steps=1, policy=0, kl=.02), state(updated=True, steps=2, policy=1)],
    [state(updated=False, steps=0, policy=0), state(updated=True, steps=1, policy=1)],
    [state(updated=True, steps=1, policy=1), state(updated=True, steps=1, policy=2)],
    [state(updated=True, steps=1, policy=0)],
])
def test_update_sequence_rejects_counter_or_zero_step_misattribution(bad):
    with pytest.raises(RuntimeError):
        launcher._validate_completed_update_sequence(base_state(bad), bad)


def test_runtime_settings_defaults_learning_rate_override_to_false():
    settings = launcher._runtime_settings({})
    assert settings['override_learning_rate'] is False


def test_runtime_settings_requires_explicit_boolean_learning_rate_override():
    with pytest.raises(RuntimeError, match='override_learning_rate'):
        launcher._runtime_settings({'override_learning_rate': 1})


def test_runtime_settings_preserves_explicit_learning_rate_override():
    assert launcher._runtime_settings({'override_learning_rate': True})['override_learning_rate'] is True
