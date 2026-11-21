"""Disposable synthetic environments test collection, never game performance."""
from dataclasses import replace
import json
import threading
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dawn_rl.hcr import HCRAction
from dawn_rl.live_env import TerminalBeforeDispatch
from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
from dawn_rl.live_training import (
    CollectionCancelled, CollectionError, CollectorConfig, TrainingLimits,
    collect_rollout, run_training,
)
from dawn_rl.ppo import PPOConfig, PPOTrainer


@pytest.fixture(scope="module", autouse=True)
def limited_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def trainer():
    torch.manual_seed(7)
    model = HudImpalaActorCritic(HudPolicyConfig(
        image_height=16, image_width=32, depths=(4, 8, 8),
        embedding_dim=32, hidden_dim=16, hud_embedding_dim=8,
        fuel_height=8, fuel_width=32, rpm_height=16, rpm_width=16,
    ))
    return PPOTrainer(model, PPOConfig(epochs=1, minibatch_size=8, target_kl=None))


class FakeRace:
    """Finite fake with tagged pixels and explicit accepted-action receipts."""

    def __init__(self, trainer, *, length=4, truncated=False):
        self.trainer = trainer
        self.length = length
        self.truncated = truncated
        self.actions = []
        self.halted = False
        self.halt_count = 0
        self.closed = False
        self.resets = 0
        self.index = 0
        self.reject = None
        self.fail_reset = False
        self.fail_step = False
        self.fail_halt = False
        self.fail_close = False
        self.mutate = None
        self.reward = 1.0

    def observation(self):
        return {name: np.full(shape, 13 + self.index, dtype=np.uint8)
                for name, shape in self.trainer.model.config.observation_shapes.items()}

    def reset(self):
        self.resets += 1
        self.index = 0
        self.halted = False
        if self.fail_reset:
            raise RuntimeError("reset failed")
        return self.observation(), {"source": "synthetic unit test"}

    def step(self, action):
        assert not self.halted
        assert isinstance(action, HCRAction)
        if self.fail_step:
            raise RuntimeError("device source failed")
        self.actions.append(action)
        self.index += 1
        if self.mutate is not None:
            self.mutate()
        done = self.index >= self.length
        info = {"action_accepted": True, "executed_action": int(action),
                "distance_m": float(self.index), "max_distance_m": float(self.index)}
        if self.reject:
            info.update(self.reject)
        return self.observation(), self.reward, done and not self.truncated, done and self.truncated, info

    def halt(self):
        self.halt_count += 1
        if self.fail_halt:
            raise RuntimeError("pause unconfirmed")
        self.halted = True

    def close(self):
        self.closed = True
        if self.fail_close:
            raise RuntimeError("cleanup failed")
        self.halted = True


class LateTerminalRace(FakeRace):
    """A terminal arrives under the previous hold before the next dispatch."""

    def __init__(self, trainer):
        super().__init__(trainer, length=100)
        self.step_calls = 0
        self.extension_reward = -5.0
        self.extension_overrides = {}
        self.terminal_before_first_action = False
        self.first_reward_deferred = False

    def reset(self):
        observation, info = super().reset()
        info.update(observation_captured_at=time.monotonic(), source_sequence_id=1,
                    observation_generation=1, history_invalidations=0,
                    history_valid_frames=4, episode_id=1, game_state="gameplay")
        return observation, info

    def step(self, action):
        self.step_calls += 1
        if self.actions or self.terminal_before_first_action:
            info = dict(observation_captured_at=time.monotonic(), source_sequence_id=3,
                        observation_generation=2, history_invalidations=0,
                        history_valid_frames=0, episode_id=1, game_state="terminal",
                        distance_m=None, raw_distance_m=12.0, distance_confidence=0.5,
                        reward_deferred=False, reward_deferred_seconds=0.0)
            info.update(self.extension_overrides)
            raise TerminalBeforeDispatch(self.extension_reward, info)
        observation, reward, terminated, truncated, info = super().step(action)
        self.previous_captured_at = time.monotonic()
        info.update(observation_captured_at=self.previous_captured_at, source_sequence_id=2,
                    action_source_sequence_id=1, observation_generation=1,
                    history_invalidations=0, history_valid_frames=4, episode_id=1,
                    game_state="gameplay", scheduled_at=self.previous_captured_at,
                    reward_deferred=self.first_reward_deferred,
                    reward_deferred_seconds=0.05 if self.first_reward_deferred else 0.0)
        if self.first_reward_deferred:
            info["distance_m"] = None
            reward = 0.0
        return observation, reward, terminated, truncated, info


@pytest.mark.parametrize("deferred", [False, True])
def test_terminal_before_next_dispatch_finishes_previous_executed_action(trainer, deferred):
    env = LateTerminalRace(trainer)
    env.first_reward_deferred = deferred
    result = collect_rollout(trainer, env, CollectorConfig(max_steps=8))
    batch, audit = result.batch, result.transitions[0]
    assert env.step_calls == 2 and len(env.actions) == batch.size == 1
    assert batch.actions.tolist() == [int(env.actions[0])]
    with torch.inference_mode():
        _, expected_log_prob, _, expected_value = trainer.model.get_action_and_value(
            batch.observations, action=batch.actions)
    assert torch.allclose(batch.old_log_probs, expected_log_prob, atol=1e-6)
    assert torch.allclose(batch.values, expected_value, atol=1e-6)
    assert batch.rewards.tolist() == [-5.0 if deferred else -4.0]
    assert batch.terminated.tolist() == [True]
    assert batch.truncated.tolist() == [False]
    assert batch.next_values.tolist() == [0.0]
    assert audit["action_accepted"] and audit["late_terminal"]
    assert audit["old_log_probability"] == pytest.approx(batch.old_log_probs[0].item())
    assert audit["scheduled_at"] == env.previous_captured_at
    assert audit["decision_source_sequence_id"] == 1
    assert audit["outcome_source_sequence_id"] == 3
    assert audit["outcome_observation_generation"] == 2
    assert audit["outcome_history_invalidations"] == 0
    assert audit["outcome_history_valid_frames"] == 0
    assert audit["outcome_observation_captured_at"] > env.previous_captured_at
    assert audit["distance_m"] is None and audit["raw_distance_m"] == 12.0
    assert audit["distance_confidence"] == 0.5
    assert audit["terminal_extension_reward"] == -5.0
    assert audit["pre_terminal_reward_deferred"] is deferred
    assert audit["pre_terminal_reward_deferred_seconds"] == (0.05 if deferred else 0.0)
    assert not audit["reward_deferred"] and audit["reward_deferred_seconds"] == 0.0
    assert result.metrics["episode_complete"] and result.metrics["termination_reason"] == "terminal"
    assert result.metrics["episode_return"] == batch.rewards[0].item()
    assert env.halted and env.halt_count == 1 and trainer.optimizer_steps == 0


@pytest.mark.parametrize("override", [
    {"game_state": "gameplay"}, {"source_sequence_id": 2},
    {"observation_captured_at": 0.0}, {"observation_generation": None},
    {"history_invalidations": 1}, {"episode_id": 2},
    {"distance_m": float("nan")}, {"reward_deferred": True},
    {"reward_deferred_seconds": 0.1},
])
def test_invalid_late_terminal_provenance_prevents_optimizer(trainer, tmp_path, override):
    env = LateTerminalRace(trainer)
    env.extension_overrides = override
    with pytest.raises(CollectionError, match="late terminal"):
        run_training(trainer, env, tmp_path, limits=TrainingLimits(max_updates=1))
    assert env.halted and env.closed and trainer.optimizer_steps == 0
    assert not (tmp_path / "checkpoint-latest.pt").exists()


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), True, "-5", 1e308])
def test_invalid_late_terminal_reward_or_overflow_prevents_optimizer(trainer, tmp_path, reward):
    env = LateTerminalRace(trainer)
    env.extension_reward = reward
    if reward == 1e308:
        env.reward = 1e308  # Both individually finite; their sum overflows.
    with pytest.raises(CollectionError, match="late terminal"):
        run_training(trainer, env, tmp_path, limits=TrainingLimits(max_updates=1))
    assert env.halted and env.closed and trainer.optimizer_steps == 0


def test_terminal_without_previous_execution_cannot_manufacture_a_transition(trainer, tmp_path):
    env = LateTerminalRace(trainer)
    env.terminal_before_first_action = True
    with pytest.raises(CollectionError, match="no previously executed action"):
        run_training(trainer, env, tmp_path, limits=TrainingLimits(max_updates=1))
    assert not env.actions and env.halted and env.closed and trainer.optimizer_steps == 0


def test_chronological_categorical_rollout_matches_executed_actions(trainer, monkeypatch):
    env = FakeRace(trainer, length=8)
    original = trainer.model.get_action_and_value
    modes = []

    def tracked(*args, **kwargs):
        modes.append(kwargs.get("deterministic"))
        return original(*args, **kwargs)

    monkeypatch.setattr(trainer.model, "get_action_and_value", tracked)
    before = {name: value.clone() for name, value in trainer.model.state_dict().items()}
    result = collect_rollout(trainer, env, CollectorConfig(max_steps=10))
    batch = result.batch
    assert batch.size == 8
    assert batch.actions.tolist() == [int(value) for value in env.actions]
    assert modes == [False] * 8
    assert batch.observations["screen"][:, 0, 0, 0].tolist() == list(range(13, 21))
    with torch.inference_mode():
        _, logs, _, values = original(batch.observations, action=batch.actions)
    assert torch.allclose(batch.old_log_probs, logs, atol=1e-6)
    assert torch.allclose(batch.values, values, atol=1e-6)
    assert batch.terminated.tolist() == [False] * 7 + [True]
    assert batch.next_values[-1].item() == 0
    assert result.metrics["episode_return"] == 8.0
    assert env.halted and env.halt_count == 1
    assert trainer.optimizer_steps == 0
    assert all(torch.equal(value, before[name]) for name, value in trainer.model.state_dict().items())


@pytest.mark.parametrize("time_limit", [False, True])
def test_cutoffs_bootstrap_final_observation_before_reset(trainer, time_limit):
    env = FakeRace(trainer, length=3 if time_limit else 100, truncated=time_limit)
    result = collect_rollout(trainer, env, CollectorConfig(max_steps=3))
    with torch.inference_mode():
        _, expected = trainer.model({name: torch.from_numpy(value).unsqueeze(0)
                                     for name, value in env.observation().items()})
    assert result.batch.size == 3
    assert result.batch.truncated[-1]
    assert not result.batch.terminated.any()
    assert result.batch.next_values[-1].item() == pytest.approx(expected.item())
    assert env.resets == 1


@pytest.mark.parametrize("receipt", [
    {"action_accepted": False}, {"action_accepted": 1}, {"executed_action": None},
    {"executed_action": True}, {"executed_action": 99}, {"executed_action": 1.0},
])
def test_rejected_or_mismatched_actions_discard_rollout(trainer, receipt):
    env = FakeRace(trainer)
    env.reject = receipt
    with pytest.raises(CollectionError, match="receipt"):
        collect_rollout(trainer, env)
    assert env.halted
    assert trainer.optimizer_steps == 0


@pytest.mark.parametrize("mutation", ["version", "parameter", "training"])
def test_policy_must_stay_frozen_throughout_collection(trainer, mutation):
    env = FakeRace(trainer)

    def mutate():
        if mutation == "version":
            trainer.policy_version += 1
        elif mutation == "parameter":
            with torch.no_grad():
                next(trainer.model.parameters()).add_(0.001)
        else:
            trainer.model.train()

    env.mutate = mutate
    with pytest.raises(CollectionError, match="policy changed"):
        collect_rollout(trainer, env)
    assert env.halted


@pytest.mark.parametrize("stage", ["reset", "step", "halt"])
def test_failures_never_reach_optimizer(trainer, tmp_path, stage):
    env = FakeRace(trainer)
    setattr(env, "fail_" + stage, True)
    with pytest.raises(RuntimeError):
        run_training(trainer, env, tmp_path)
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["status"] == "failed"
    assert not status["training_started"]
    assert trainer.optimizer_steps == 0
    assert env.halt_count == 1
    assert env.closed
    assert not (tmp_path / "checkpoint-latest.pt").exists()


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), True, "1"])
def test_invalid_rewards_discard_rollout(trainer, reward):
    env = FakeRace(trainer)
    env.reward = reward
    with pytest.raises(CollectionError, match="reward"):
        collect_rollout(trainer, env)
    assert env.halted


def test_source_age_is_checked_before_inference(trainer, monkeypatch):
    env = FakeRace(trainer)
    reset = env.reset

    def stale():
        obs, info = reset()
        info.update(observation_captured_at=time.monotonic() - 1,
                    max_frame_age_seconds=0.05, history_valid_frames=4)
        return obs, info

    env.reset = stale
    sampled = []
    monkeypatch.setattr(trainer.model, "get_action_and_value", lambda *a, **kw: sampled.append(True))
    with pytest.raises(CollectionError, match="stale"):
        collect_rollout(trainer, env)
    assert not sampled
    assert not env.actions
    assert env.halted


def test_deferred_progress_remains_explicit_in_rollout_and_audit(trainer):
    env = FakeRace(trainer, length=2)
    original_step = env.step

    def deferred_then_measured(action):
        obs, reward, done, truncated, info = original_step(action)
        if env.index == 1:
            reward = 0.0
            info.update(distance_m=None, raw_distance_m=999.0, distance_confidence=0.4,
                        reward_deferred=True, reward_deferred_seconds=0.05)
        else:
            reward = 2.0
            info.update(reward_deferred=False, reward_deferred_seconds=0.0)
        return obs, reward, done, truncated, info

    env.step = deferred_then_measured
    result = collect_rollout(trainer, env)
    assert result.batch.rewards.tolist() == [0.0, 2.0]
    assert result.metrics["reward_deferred_steps"] == 1
    assert result.metrics["episode_return"] == 2.0
    assert result.transitions[0]["distance_m"] is None
    assert result.transitions[0]["raw_distance_m"] == 999.0
    assert result.transitions[0]["reward_deferred_seconds"] == 0.05
    assert not result.transitions[1]["reward_deferred"]


@pytest.mark.parametrize("metadata", [
    {"distance_m": 0.0}, {"reward_deferred": 1},
    {"reward_deferred_seconds": -0.1}, {"reward_deferred_seconds": 0.0},
    {"reward_deferred": False},
])
def test_inconsistent_deferred_reward_provenance_discards_rollout(trainer, metadata):
    env = FakeRace(trainer, length=3)
    env.reward = 0.0
    env.reject = {"distance_m": None, "reward_deferred": True,
                  "reward_deferred_seconds": 0.05, **metadata}
    with pytest.raises(CollectionError, match="deferred"):
        collect_rollout(trainer, env)
    assert env.halted and trainer.optimizer_steps == 0


def test_padded_history_is_not_a_live_observation(trainer):
    env = FakeRace(trainer)
    reset = env.reset

    def padded():
        obs, info = reset()
        info.update(observation_captured_at=time.monotonic(), history_valid_frames=1)
        return obs, info

    env.reset = padded
    with pytest.raises(CollectionError, match="four genuine"):
        collect_rollout(trainer, env)
    assert env.halted and not env.actions


def test_terminal_image_does_not_require_fresh_gameplay_history(trainer):
    env = FakeRace(trainer, length=1)
    step = env.step

    def terminal(action):
        obs, reward, done, truncated, info = step(action)
        info.update(observation_captured_at=time.monotonic() - 1, history_valid_frames=0)
        return obs, reward, done, truncated, info

    env.step = terminal
    result = collect_rollout(trainer, env)
    assert result.batch.terminated[-1]
    assert result.batch.next_values[-1] == 0


def test_action_receipt_must_reference_sampled_observation(trainer):
    env = FakeRace(trainer, length=1)
    reset, step = env.reset, env.step

    def tagged_reset():
        observation, info = reset()
        info["source_sequence_id"] = 17
        return observation, info

    def wrong_receipt(action):
        observation, reward, done, truncated, info = step(action)
        info["action_source_sequence_id"] = 18
        return observation, reward, done, truncated, info

    env.reset, env.step = tagged_reset, wrong_receipt
    with pytest.raises(CollectionError, match="different source observation"):
        collect_rollout(trainer, env)
    assert env.halted


def test_observation_and_action_provenance_survive_in_audit(trainer):
    env = FakeRace(trainer, length=1)
    reset, step = env.reset, env.step

    def tagged_reset():
        observation, info = reset()
        info["source_sequence_id"] = 2 ** 60
        return observation, info

    def tagged_step(action):
        observation, reward, done, truncated, info = step(action)
        info.update(action_source_sequence_id=2 ** 60, source_sequence_id=2 ** 60 + 1,
                    scheduled_at=100.0, effective_input_at=None, source_age_at_schedule_ms=23.0)
        return observation, reward, done, truncated, info

    env.reset, env.step = tagged_reset, tagged_step
    result = collect_rollout(trainer, env)
    audit = result.transitions[0]
    assert audit["decision_source_sequence_id"] == 2 ** 60
    assert audit["outcome_source_sequence_id"] == 2 ** 60 + 1
    assert audit["scheduled_at"] == 100.0
    assert audit["effective_input_at"] is None
    assert audit["old_log_probability"] == pytest.approx(result.batch.old_log_probs[0].item())


def test_environment_timing_metrics_reach_training_observer(trainer, tmp_path):
    env = FakeRace(trainer, length=1)
    env.metrics = lambda: {"observed_source_hz": 30.0, "scheduled_action_hz": 20.0,
                           "publication_age_p95_ms": 21.0, "source_age_at_schedule_p95_ms": 26.0}
    seen = []
    trainer.observer = lambda owner, batch, metrics: seen.append(metrics)
    run_training(trainer, env, tmp_path, limits=TrainingLimits(max_updates=1))
    assert seen[0]["observed_source_hz"] == 30.0
    assert seen[0]["scheduled_action_hz"] == 20.0
    assert seen[0]["publication_age_p95_ms"] == 21.0


def test_cancelled_partial_rollout_is_discarded_and_halted(trainer):
    env = FakeRace(trainer)
    stop = threading.Event()
    env.mutate = stop.set
    with pytest.raises(CollectionCancelled):
        collect_rollout(trainer, env, stop_event=stop)
    assert env.halted
    assert trainer.optimizer_steps == 0


def test_time_budget_before_reset_never_starts_race(trainer):
    env = FakeRace(trainer)
    with pytest.raises(CollectionCancelled):
        collect_rollout(trainer, env, deadline=0.0)
    assert env.resets == 0
    assert env.halted


def test_supervisor_halts_then_updates_checkpoints_and_observes(trainer, tmp_path, monkeypatch):
    env = FakeRace(trainer)
    callback_metrics = []
    update = trainer.update

    def checked(batch):
        assert env.halted
        return update(batch)

    monkeypatch.setattr(trainer, "update", checked)

    class Recorder:
        def on_ppo_update(self, owner, batch, metrics):
            assert env.halted
            assert owner.optimizer_steps > 0
            callback_metrics.append(metrics)

    result = run_training(trainer, env, tmp_path, limits=TrainingLimits(max_updates=2), recorder=Recorder())
    assert result["status"] == "completed"
    assert result["training_started"]
    assert result["updates_completed"] == 2
    assert result["transitions_collected"] == 8
    assert trainer.policy_version == 2
    assert env.resets == 2 and env.halt_count == 2 and env.closed
    assert len(callback_metrics) == 2
    assert callback_metrics[-1]["episode_return"] == 4
    assert callback_metrics[-1]["distance_m"] == 4
    checkpoint = PPOTrainer.load_checkpoint(tmp_path / "checkpoint-latest.pt")
    assert checkpoint.policy_version == trainer.policy_version
    assert checkpoint.optimizer_steps == trainer.optimizer_steps
    for actual, expected in zip(checkpoint.model.parameters(), trainer.model.parameters()):
        assert torch.equal(actual, expected)
    events = [json.loads(line)["event"] for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert events == (["run_started"] + ["transition"] * 4 + ["rollout_collected", "update_completed"]
                      + ["transition"] * 4 + ["rollout_collected", "update_completed", "run_finished"])


def test_resume_preserves_counters_and_uses_fresh_run_directory(trainer, tmp_path):
    run_training(trainer, FakeRace(trainer), tmp_path / "first", limits=TrainingLimits(max_updates=1))
    restored = PPOTrainer.load_checkpoint(tmp_path / "first/checkpoint-latest.pt")
    assert restored.policy_version == 1
    result = run_training(restored, FakeRace(restored), tmp_path / "resumed", limits=TrainingLimits(max_updates=1))
    assert result["initial_counters"]["policy_version"] == 1
    assert result["learner_counters"]["policy_version"] == 2
    assert result["updates_completed"] == 1
    with pytest.raises(FileExistsError):
        run_training(restored, FakeRace(restored), tmp_path / "resumed")


def test_transition_budget_is_exact(trainer, tmp_path):
    result = run_training(trainer, FakeRace(trainer, length=100), tmp_path,
                          limits=TrainingLimits(max_updates=10, max_transitions=3),
                          collector_config=CollectorConfig(max_steps=50))
    assert result["transitions_collected"] == 3
    assert trainer.transitions_processed == 3
    assert result["stop_reason"] == "transition_limit"


def test_observer_failure_does_not_reapply_rollout(trainer, tmp_path):
    env = FakeRace(trainer)

    def broken(*args):
        raise RuntimeError("diagnostics failed")

    trainer.observer = broken
    result = run_training(trainer, env, tmp_path, limits=TrainingLimits(max_updates=1))
    assert result["updates_completed"] == 1
    assert result["last_update"]["observer_error"]["type"] == "RuntimeError"
    assert trainer.observer is broken
    assert trainer.policy_version == 1


def test_cleanup_failure_is_visible_after_committed_update(trainer, tmp_path):
    env = FakeRace(trainer)
    env.fail_close = True
    with pytest.raises(RuntimeError, match="cleanup"):
        run_training(trainer, env, tmp_path, limits=TrainingLimits(max_updates=1))
    state = json.loads((tmp_path / "status.json").read_text())
    assert state["status"] == "failed"
    assert state["updates_completed"] == 1
    assert not state["environment_closed"]
    assert (tmp_path / "checkpoint-latest.pt").exists()


@pytest.mark.parametrize("config", [
    lambda: CollectorConfig(max_steps=0), lambda: CollectorConfig(max_steps=True),
    lambda: CollectorConfig(max_episode_seconds=float("nan")),
    lambda: TrainingLimits(max_updates=0), lambda: TrainingLimits(max_transitions=0),
    lambda: TrainingLimits(max_seconds=0),
])
def test_invalid_limits(config):
    with pytest.raises(ValueError):
        config()
