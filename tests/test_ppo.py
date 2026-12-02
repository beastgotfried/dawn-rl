from dataclasses import replace
import math

import pytest

torch = pytest.importorskip("torch")

from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
from dawn_rl.ppo import PPOConfig, PPOTrainer, RolloutBatch, compute_gae


@pytest.fixture(scope="module", autouse=True)
def limited_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def model():
    torch.manual_seed(7)
    return HudImpalaActorCritic(HudPolicyConfig(
        image_height=16, image_width=32, depths=(4, 8, 8),
        embedding_dim=32, hidden_dim=16, hud_embedding_dim=8,
        fuel_height=8, fuel_width=32, rpm_height=16, rpm_width=16,
    ))


def make_rollout(model, length=8, version=0):
    observations = {name: torch.randint(0, 256, (length, *shape), dtype=torch.uint8)
                    for name, shape in model.config.observation_shapes.items()}
    with torch.no_grad():
        actions, log_probs, _, values = model.get_action_and_value(observations)
    terminated = torch.zeros(length, dtype=torch.bool)
    terminated[-1] = True
    return RolloutBatch(observations, actions, torch.linspace(-0.5, 1, length),
                        values, log_probs, torch.roll(values, -1), terminated,
                        torch.zeros(length, dtype=torch.bool), version)


@pytest.mark.parametrize("kwargs", [
    {"learning_rate": 0}, {"learning_rate": float("nan")}, {"learning_rate": True},
    {"gamma": -0.1}, {"gamma": 1.01}, {"gae_lambda": float("inf")},
    {"clip_coef": 0}, {"clip_coef": 1.1}, {"entropy_coef": -0.1},
    {"value_coef": -1}, {"max_grad_norm": 0}, {"epochs": True},
    {"epochs": 1.5}, {"minibatch_size": 0}, {"normalize_advantages": 1},
    {"target_kl": 0}, {"target_kl": -1},
])
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        PPOConfig(**kwargs)


def test_rollout_owns_detached_copies(model):
    batch = make_rollout(model)
    tracked = batch.old_log_probs.detach().clone().requires_grad_()
    owned = replace(batch, old_log_probs=tracked)
    with torch.no_grad():
        tracked.zero_()
    assert not owned.old_log_probs.requires_grad
    assert not torch.equal(owned.old_log_probs, tracked)
    original = batch.observations["screen"].clone()
    owned.observations["screen"].zero_()
    assert torch.equal(batch.observations["screen"], original)


@pytest.mark.parametrize("field,value,error", [
    ("actions", torch.tensor([0., 1.]), TypeError),
    ("actions", torch.tensor([0, 3]), ValueError),
    ("actions", torch.tensor([0, -1]), ValueError),
    ("rewards", torch.tensor([0., float("inf")]), ValueError),
    ("values", torch.tensor([float("nan"), 1.]), ValueError),
    ("next_values", torch.tensor([1., float("inf")]), ValueError),
    ("old_log_probs", torch.tensor([0.1, -0.2]), ValueError),
    ("old_log_probs", torch.tensor([float("nan"), -0.2]), ValueError),
    ("terminated", torch.tensor([0, 1]), TypeError),
    ("truncated", torch.tensor([0., 1.]), TypeError),
    ("rewards", torch.ones(2, 1), ValueError),
    ("policy_version", torch.tensor([0, 1]), ValueError),
    ("policy_version", -1, ValueError),
])
def test_rollout_rejects_bad_metadata(model, field, value, error):
    batch = make_rollout(model, length=2)
    with pytest.raises(error):
        replace(batch, **{field: value})


def test_rollout_rejects_empty_mismatched_and_float_images(model):
    batch = make_rollout(model, length=2)
    with pytest.raises(ValueError):
        replace(batch, observations={name: value[:0] for name, value in batch.observations.items()})
    with pytest.raises(ValueError):
        replace(batch, observations={**batch.observations, "fuel": batch.observations["fuel"][:1]})
    with pytest.raises(ValueError):
        replace(batch, observations={**batch.observations, "rpm": batch.observations["rpm"].float()})
    with pytest.raises(ValueError):
        replace(batch, observations={"screen": batch.observations["screen"]})


def test_gae_distinguishes_terminal_truncation_and_rollout_end(model):
    batch = replace(make_rollout(model, length=3),
                    rewards=torch.tensor([1., 2., 3.]), values=torch.tensor([0.5, 1., 2.]),
                    next_values=torch.tensor([1., 2., 4.]),
                    terminated=torch.tensor([False, True, False]))
    cfg = PPOConfig(gamma=1, gae_lambda=1)
    advantages, returns = compute_gae(batch, cfg)
    assert torch.equal(advantages, torch.tensor([2.5, 1., 5.]))
    assert torch.equal(returns, torch.tensor([3., 2., 7.]))
    truncated = replace(batch, terminated=torch.zeros(3, dtype=torch.bool),
                        truncated=torch.tensor([False, True, False]))
    advantages, returns = compute_gae(truncated, cfg)
    assert torch.equal(advantages, torch.tensor([4.5, 3., 5.]))
    assert torch.equal(returns, torch.tensor([5., 4., 7.]))
    both = replace(batch, truncated=torch.tensor([False, True, False]))
    assert torch.equal(compute_gae(both, cfg)[0], torch.tensor([2.5, 1., 5.]))


def test_gae_does_not_cross_episode_boundary(model):
    batch = replace(make_rollout(model, length=3),
                    rewards=torch.tensor([0., 0., 1000.]), values=torch.zeros(3), next_values=torch.zeros(3),
                    terminated=torch.tensor([False, True, True]))
    assert torch.equal(compute_gae(batch, PPOConfig(gamma=1, gae_lambda=1))[0], torch.tensor([0., 0., 1000.]))


def test_gae_zero_lambda_is_one_step_td(model):
    batch = replace(make_rollout(model, length=2), rewards=torch.tensor([1., 2.]),
                    values=torch.tensor([.4, .5]), next_values=torch.tensor([.5, 99.]))
    advantages, returns = compute_gae(batch, PPOConfig(gamma=.9, gae_lambda=0))
    assert torch.allclose(advantages, torch.tensor([1.05, 1.5]))
    assert torch.allclose(returns, torch.tensor([1.45, 2.]))


def test_ppo_updates_every_network_branch_and_preserves_old_policy_data(model):
    trainer = PPOTrainer(model, PPOConfig(epochs=2, minibatch_size=4, target_kl=None))
    batch = make_rollout(model)
    logs_before = batch.old_log_probs.clone()
    values_before = batch.values.clone()
    weights_before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    stats = trainer.update(batch)
    assert stats["updated"] and stats["optimizer_steps"] == 4
    assert stats["policy_version"] == trainer.policy_version == 1
    assert stats["total_optimizer_steps"] == 4
    assert trainer.transitions_processed == 8
    assert not model.training
    assert torch.equal(batch.old_log_probs, logs_before)
    assert torch.equal(batch.values, values_before)
    for prefix in ("encoder.", "embedding.", "fuel_encoder.", "rpm_encoder.", "mlp.", "policy_head.", "value_head."):
        assert any(not torch.equal(weights_before[name], parameter)
                   for name, parameter in model.named_parameters() if name.startswith(prefix))
    for field in ("loss", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"):
        assert math.isfinite(stats[field])
    with pytest.raises(ValueError, match="policy_version"):
        trainer.update(batch)


def test_single_transition_and_constant_advantages_stay_finite(model):
    trainer = PPOTrainer(model, PPOConfig(epochs=1, minibatch_size=32, target_kl=None))
    stats = trainer.update(make_rollout(model, length=1))
    assert stats["optimizer_steps"] == 1
    assert math.isfinite(stats["loss"])
    assert stats["explained_variance_before_update"] is None


def test_target_kl_stops_before_offending_minibatch_changes_weights(model):
    trainer = PPOTrainer(model, PPOConfig(epochs=4, target_kl=1e-4))
    batch = replace(make_rollout(model), old_log_probs=torch.full((8,), -10.))
    before = {name: parameter.clone() for name, parameter in model.named_parameters()}
    stats = trainer.update(batch)
    assert not stats["updated"] and stats["optimizer_steps"] == 0
    assert stats["early_stop_kl"] > 1e-4
    assert trainer.policy_version == 0
    assert all(torch.equal(before[name], parameter) for name, parameter in model.named_parameters())


def test_mutated_nonfinite_rollout_is_revalidated_before_updating(model):
    trainer = PPOTrainer(model)
    batch = make_rollout(model)
    batch.rewards[0] = float("nan")
    with pytest.raises(ValueError, match="rewards"):
        trainer.update(batch)
    assert trainer.optimizer_steps == 0 and trainer.policy_version == 0


def test_wrong_image_shape_rejected_before_update(model):
    trainer = PPOTrainer(model)
    batch = make_rollout(model)
    wrong = replace(batch, observations={**batch.observations, "screen": batch.observations["screen"][:, :, :, :-1]})
    with pytest.raises(ValueError, match="shape"):
        trainer.update(wrong)


def test_exception_rolls_back_earlier_minibatches_and_optimizer(model, monkeypatch):
    trainer = PPOTrainer(model, PPOConfig(epochs=1, minibatch_size=2, target_kl=None))
    batch = make_rollout(model)
    before = {name: parameter.clone() for name, parameter in model.named_parameters()}
    shuffle = trainer.shuffle_generator.get_state().clone()
    original_step = trainer.optimizer.step
    calls = 0

    def failing_step(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated optimizer failure")
        return original_step(*args, **kwargs)

    monkeypatch.setattr(trainer.optimizer, "step", failing_step)
    with pytest.raises(RuntimeError, match="simulated"):
        trainer.update(batch)
    assert all(torch.equal(before[name], parameter) for name, parameter in model.named_parameters())
    assert trainer.optimizer.state_dict()["state"] == {}
    assert torch.equal(shuffle, trainer.shuffle_generator.get_state())
    assert trainer.policy_version == trainer.optimizer_steps == trainer.transitions_processed == 0
    assert not model.training


def test_checkpoint_restores_optimizer_and_exact_cpu_continuation(model, tmp_path):
    trainer = PPOTrainer(model, PPOConfig(epochs=2, minibatch_size=3, target_kl=None), seed=23)
    trainer.update(make_rollout(model))
    path = trainer.save_checkpoint(tmp_path / "learner.pt")
    restored = PPOTrainer.load_checkpoint(path)
    assert restored.config == trainer.config
    assert restored.policy_version == trainer.policy_version == 1
    assert restored.optimizer_steps == trainer.optimizer_steps
    assert restored.rollouts_processed == trainer.rollouts_processed
    assert restored.optimizer.state_dict()["state"]
    batch = make_rollout(model, length=7, version=1)
    first = trainer.update(batch)
    second = restored.update(batch)
    # Wall-clock diagnostic duration is intentionally not bitwise reproducible.
    assert first.pop("final_full_batch_diagnostic_seconds") >= 0
    assert second.pop("final_full_batch_diagnostic_seconds") >= 0
    assert first == second
    for left, right in zip(trainer.model.parameters(), restored.model.parameters()):
        assert torch.equal(left, right)


def test_checkpoint_rng_restore_and_optout(model, tmp_path):
    trainer = PPOTrainer(model)
    path = trainer.save_checkpoint(tmp_path / "learner.pt")
    expected = torch.rand(5)
    PPOTrainer.load_checkpoint(path)
    assert torch.equal(torch.rand(5), expected)
    before = torch.get_rng_state().clone()
    PPOTrainer.load_checkpoint(path, restore_rng=False)
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("field,value", [
    ("checkpoint_type", "policy_only"), ("model_type", "unknown"),
    ("format_version", 8), ("action_names", ["accelerate", "coast", "brake_reverse"]),
    ("ppo_config", {"gamma": 5}), ("policy_version", -1),
    ("optimizer_state", []), ("shuffle_rng_state", torch.ones(4)),
])
def test_invalid_learner_checkpoints_are_rejected(model, tmp_path, field, value):
    path = PPOTrainer(model).save_checkpoint(tmp_path / "learner.pt")
    payload = torch.load(path, weights_only=True)
    payload[field] = value
    torch.save(payload, path)
    with pytest.raises((ValueError, TypeError)):
        PPOTrainer.load_checkpoint(path)


def test_nonfinite_checkpoint_weights_rejected_without_rng_change(model, tmp_path):
    path = PPOTrainer(model).save_checkpoint(tmp_path / "learner.pt")
    payload = torch.load(path, weights_only=True)
    payload["model_state"]["policy_head.bias"][0] = float("nan")
    torch.save(payload, path)
    state = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="nonfinite"):
        PPOTrainer.load_checkpoint(path)
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize("corruption", ["learning_rate", "nan_learning_rate", "moment_shape", "negative_second_moment", "missing_parameter"])
def test_corrupt_optimizer_state_rejected(model, tmp_path, corruption):
    trainer = PPOTrainer(model, PPOConfig(epochs=1, target_kl=None))
    trainer.update(make_rollout(model))
    path = trainer.save_checkpoint(tmp_path / "learner.pt")
    payload = torch.load(path, weights_only=True)
    optimizer = payload["optimizer_state"]
    if corruption == "learning_rate":
        optimizer["param_groups"][0]["lr"] = 0.1
    elif corruption == "nan_learning_rate":
        optimizer["param_groups"][0]["lr"] = float("nan")
    elif corruption == "moment_shape":
        first = next(iter(optimizer["state"].values()))
        first["exp_avg"] = torch.zeros(1)
    elif corruption == "negative_second_moment":
        first = next(iter(optimizer["state"].values()))
        first["exp_avg_sq"].fill_(-1)
    else:
        optimizer["state"].pop(next(iter(optimizer["state"])))
    torch.save(payload, path)
    with pytest.raises(ValueError):
        PPOTrainer.load_checkpoint(path)


def test_observer_sees_committed_update_and_cannot_mutate_returned_metrics(model):
    seen = []

    def observer(trainer, batch, metrics):
        assert not trainer.model.training
        assert trainer.policy_version == metrics["policy_version"] == 1
        assert trainer.optimizer_steps == metrics["total_optimizer_steps"]
        assert batch.policy_version == 0  # The consumed rollout remains identifiable.
        seen.append(metrics.copy())
        metrics["policy_version"] = 999

    trainer = PPOTrainer(model, PPOConfig(epochs=1, target_kl=None), observer=observer)
    stats = trainer.update(make_rollout(model))
    assert len(seen) == 1 and stats["policy_version"] == 1
    assert "observer_error" not in stats


def test_observer_failure_does_not_rollback_successful_update(model):
    def failing_observer(*args):
        raise OSError("private path or arbitrary diagnostic details")

    trainer = PPOTrainer(model, PPOConfig(epochs=1, target_kl=None), observer=failing_observer)
    before = {name: parameter.clone() for name, parameter in model.named_parameters()}
    stats = trainer.update(make_rollout(model))
    assert stats["updated"] and trainer.policy_version == 1
    assert any(not torch.equal(before[name], parameter) for name, parameter in model.named_parameters())
    assert stats["observer_error"]["type"] == "OSError"
    assert "private" not in str(stats["observer_error"])


def test_observer_not_called_for_failed_update(model, monkeypatch):
    calls = []
    trainer = PPOTrainer(model, observer=lambda *args: calls.append(args))
    def fail_step():
        raise RuntimeError("optimizer stopped")
    monkeypatch.setattr(trainer.optimizer, "step", fail_step)
    with pytest.raises(RuntimeError, match="optimizer stopped"):
        trainer.update(make_rollout(model))
    assert calls == []


def test_observer_is_runtime_only_and_invalid_observer_rejected(model, tmp_path):
    with pytest.raises(TypeError, match="observer"):
        PPOTrainer(model, observer=True)
    trainer = PPOTrainer(model, observer=lambda *args: None)
    restored = PPOTrainer.load_checkpoint(trainer.save_checkpoint(tmp_path / "learner.pt"))
    assert restored.observer is None
