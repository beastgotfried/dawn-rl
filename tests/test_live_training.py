"""Disposable synthetic environments test collection, never game performance."""
from dataclasses import replace
import gc
import json
import threading
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dawn_rl.hcr import HCRAction
from dawn_rl.live_env import LiveEnvironmentError, LiveTimingError, TerminalBeforeDispatch
from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
from dawn_rl.live_training import (
    CollectionCancelled, CollectionError, CollectorConfig, TrainingLimits,
    collect_rollout, run_training,
)
from dawn_rl.ppo import PPOConfig, PPOTrainer


def test_history_audit_records_real_sources_and_clears_history_for_terminal():
    from dawn_rl.live_training import _audit_observation
    metadata = {"history_frame_timestamps": [1.0, 1.033, 1.067, 1.1],
                "history_frame_sequence_ids": [1, 3, 5, 7],
                "observation_captured_at": 1.1, "source_sequence_id": 7}
    audit = {}
    _audit_observation(audit, "outcome", metadata)
    assert audit["outcome_history_frame_sequence_ids"] == [1, 3, 5, 7]
    _audit_observation(audit, "outcome", {"observation_captured_at": 1.15, "source_sequence_id": 10})
    assert "outcome_history_frame_sequence_ids" not in audit
    assert "outcome_history_frame_timestamps" not in audit


def test_planned_reward_stop_consumes_only_after_complete_update_checkpoint(trainer, tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    import hashlib
    from dawn_rl import live_training
    from dawn_rl.training_boundary import consume_reward_boundary
    env = FakeRace(trainer, length=4)
    observed = []
    config = b'{}\n'
    (tmp_path / "configuration.json").write_bytes(config)
    cutoff = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    monkeypatch.setenv("HCR_TRAINING_WINDOW_ID", "test-window")
    monkeypatch.setenv("HCR_TRAINING_CUTOFF_UTC", cutoff)
    identity = {"pid": 42, "started_at": "fixture-start", "command": "fixture-trainer",
                "argv": ["fixture-trainer"]}

    def consume(directory, state):
        events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
        assert env.halted and state["last_rollout"]["halt_confirmed"]
        assert state["status"] == "checkpointed" and events[-1]["event"] == "update_completed"
        assert (directory / "checkpoint-latest.pt").is_file()
        assert state["durable_checkpoint"]["learner_counters"] == state["learner_counters"]
        observed.append(state["updates_completed"])
        # Use the real consumer receipt, including its own `kind` field. A
        # reduced mocked receipt hid the event-discriminator collision.
        request = {"schema_version": 1, "kind": "user_authorized_reward_revision",
                   "id": "revision-fixture", "consumed": False,
                   "from_run_dir": str(directory.resolve()), "started_at_utc": state["started_at_utc"],
                   "process_identity": identity, "window_id": "test-window",
                   "monitor_stop_after_utc": cutoff,
                   "requested_at_utc": datetime.now(timezone.utc).isoformat(),
                   "minimum_completed_policy_version": state["learner_counters"]["policy_version"],
                   "configuration_sha256": hashlib.sha256(config).hexdigest(),
                   "reason_evidence": {"path": "fixture-request.json", "sha256": "a" * 64}}
        (directory / "request-reward-boundary.json").write_text(json.dumps(request))
        return consume_reward_boundary(directory, state, identity=identity)

    monkeypatch.setattr(live_training, "consume_reward_boundary", consume)
    result = run_training(trainer, env, tmp_path, limits=TrainingLimits(max_updates=3))
    assert observed == [1] and env.resets == env.halt_count == 1 and env.closed
    assert result["status"] == "stopped" and result["stop_reason"] == "planned_reward_revision"
    assert result["reward_boundary_request_id"] == "revision-fixture"
    assert result["updates_completed"] == 1 and result["failed_collection_attempts"] == result["discarded_rollouts"] == 0
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert events[-2]["event"] == "reward_boundary_consumed"
    assert events[-2]["kind"] == "user_authorized_reward_revision"
    receipt = json.loads((tmp_path / "reward-boundary-consumed.json").read_text())
    assert all(events[-2][key] == value for key, value in receipt.items())
    assert receipt["durable_checkpoint"] == result["durable_checkpoint"]
    assert consume_reward_boundary(tmp_path, result, identity=identity) is None
    assert events[-1]["event"] == "run_finished" and events[-1]["reward_boundary_request_id"] == "revision-fixture"


def test_invalid_reward_boundary_request_does_not_stop_or_fail_training(trainer, tmp_path, monkeypatch):
    from dawn_rl import live_training
    env = FakeRace(trainer, length=4)
    monkeypatch.setattr(live_training, "consume_reward_boundary", lambda *_: {"accepted": False, "reason": "window_mismatch"})
    result = run_training(trainer, env, tmp_path, limits=TrainingLimits(max_updates=2))
    assert result["status"] == "completed" and result["updates_completed"] == 2
    assert result["failed_collection_attempts"] == 0 and env.resets == 2


@pytest.mark.parametrize("change", [
    {"history_frame_sequence_ids": [1, 3, 3, 7]},
    {"history_frame_timestamps": [1.0, 1.067, 1.033, 1.1]},
    {"history_frame_sequence_ids": [1, 3, 5, 8]},
    {"history_frame_timestamps": [1.0, 1.033, 1.067, 1.11]},
    {"history_frame_timestamps": [1.0, 1.033, float("nan"), 1.1]},
])
def test_history_audit_rejects_duplicate_or_mismatched_head(change):
    from dawn_rl.live_training import _audit_observation
    metadata = {"history_frame_timestamps": [1.0, 1.033, 1.067, 1.1],
                "history_frame_sequence_ids": [1, 3, 5, 7],
                "observation_captured_at": 1.1, "source_sequence_id": 7, **change}
    with pytest.raises(CollectionError, match="history"):
        _audit_observation({}, "decision", metadata)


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


def test_collection_defers_cyclic_finalizers_until_confirmed_halt(trainer, monkeypatch):
    from dawn_rl import live_training

    prior_enabled = gc.isenabled()
    prior_thresholds = gc.get_threshold()
    finalizations = []
    gc_phases = []

    class CyclicObject:
        def __init__(self):
            self.cycle = self

        def __del__(self):
            finalizations.append(env.halted)

    class GCRace(FakeRace):
        def reset(self):
            assert not gc.isenabled()
            return super().reset()

        def step(self, action):
            assert not gc.isenabled()
            for _ in range(20):
                CyclicObject()
            assert not finalizations
            return super().step(action)

        def halt(self):
            assert not gc.isenabled() and not finalizations
            super().halt()

    env = GCRace(trainer, length=3)
    original_sample = live_training._sample

    def sample(*args, **kwargs):
        assert not gc.isenabled()
        return original_sample(*args, **kwargs)

    def record_gc(phase, info):
        if phase == "start" and env.resets:
            gc_phases.append(env.halted)

    monkeypatch.setattr(live_training, "_sample", sample)
    try:
        gc.enable()
        gc.callbacks.append(record_gc)
        result = collect_rollout(trainer, env)
        assert gc.isenabled() and env.halted
        assert gc.get_threshold() == prior_thresholds
        assert result.metrics["collected_steps"] == 3
        assert finalizations == [True] * 60
        assert gc_phases and all(gc_phases)
    finally:
        if record_gc in gc.callbacks:
            gc.callbacks.remove(record_gc)
        (gc.enable if prior_enabled else gc.disable)()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("failure_stage", ["reset", "step", "halt", "cancel", "deadline"])
def test_collection_restores_gc_and_reclaims_only_after_halt(
        trainer, monkeypatch, enabled, failure_stage):
    prior_enabled = gc.isenabled()
    env = FakeRace(trainer, length=1)
    collection_calls = []
    stop = threading.Event()
    kwargs = {}
    if failure_stage in {"reset", "step", "halt"}:
        setattr(env, "fail_" + failure_stage, True)
    elif failure_stage == "cancel":
        stop.set()
        kwargs["stop_event"] = stop
    else:
        kwargs.update(deadline=0.0, clock=lambda: 1.0)

    def reclaim():
        assert env.halted and not gc.isenabled()
        collection_calls.append("after_confirmed_halt")
        return 0

    monkeypatch.setattr(gc, "collect", reclaim)
    try:
        (gc.enable if enabled else gc.disable)()
        with pytest.raises(RuntimeError):
            collect_rollout(trainer, env, **kwargs)
        assert gc.isenabled() is enabled
        assert env.halt_count == 1
        # Failed collection never completes transport retirement, even when
        # halt succeeds. Explicit GC is deferred until full cleanup.
        assert collection_calls == []
        assert trainer.optimizer_steps == 0
    finally:
        (gc.enable if prior_enabled else gc.disable)()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("failure_stage", ["step", "halt"])
def test_collection_restores_gc_after_base_exception(
        trainer, monkeypatch, enabled, error_type, failure_stage):
    prior_enabled = gc.isenabled()
    prior_thresholds = gc.get_threshold()
    env = FakeRace(trainer, length=1)
    failure = error_type("interrupted")
    collection_calls = []

    def interrupt(*args):
        assert not gc.isenabled()
        raise failure

    def reclaim():
        assert env.halted and not gc.isenabled()
        collection_calls.append("after_confirmed_halt")
        return 0

    monkeypatch.setattr(env, failure_stage, interrupt)
    monkeypatch.setattr(gc, "collect", reclaim)
    try:
        (gc.enable if enabled else gc.disable)()
        with pytest.raises(error_type) as failed:
            collect_rollout(trainer, env)
        assert failed.value is failure
        assert gc.isenabled() is enabled
        assert gc.get_threshold() == prior_thresholds
        assert collection_calls == []
        assert trainer.optimizer_steps == 0
    finally:
        (gc.enable if prior_enabled else gc.disable)()


@pytest.mark.parametrize("prior_collection_error", [False, True])
def test_post_halt_gc_failure_restores_setting_without_masking_collection_error(
        trainer, monkeypatch, prior_collection_error):
    prior_enabled = gc.isenabled()
    env = FakeRace(trainer, length=1)
    original_error = LiveEnvironmentError("control rejected")
    maintenance_error = RuntimeError("post-halt maintenance failed")

    def failed_step(action):
        assert not gc.isenabled()
        raise original_error

    def failed_collect():
        assert env.halted and not gc.isenabled()
        raise maintenance_error

    if prior_collection_error:
        env.step = failed_step
    monkeypatch.setattr(gc, "collect", failed_collect)
    try:
        gc.enable()
        with pytest.raises(RuntimeError) as failed:
            collect_rollout(trainer, env)
        assert failed.value is (original_error if prior_collection_error else maintenance_error)
        assert gc.isenabled() and env.halted and trainer.optimizer_steps == 0
    finally:
        (gc.enable if prior_enabled else gc.disable)()


@pytest.mark.parametrize("enabled", [False, True])
def test_successful_collection_restores_prior_gc_setting_before_ppo(
        trainer, monkeypatch, tmp_path, enabled):
    prior_enabled = gc.isenabled()
    env = FakeRace(trainer, length=1)
    events = []
    original_update = trainer.update

    def reclaim():
        assert env.halted and not gc.isenabled()
        events.append("reclaim")
        return 0

    def update(batch):
        assert env.halted and gc.isenabled() is enabled
        assert events == (["reclaim"] if enabled else [])
        events.append("ppo")
        return original_update(batch)

    monkeypatch.setattr(gc, "collect", reclaim)
    monkeypatch.setattr(trainer, "update", update)
    try:
        (gc.enable if enabled else gc.disable)()
        result = run_training(trainer, env, tmp_path, limits=TrainingLimits(max_updates=1))
        assert result["updates_completed"] == 1
        assert events == (["reclaim", "ppo"] if enabled else ["ppo"])
        assert gc.isenabled() is enabled
    finally:
        (gc.enable if prior_enabled else gc.disable)()


def test_post_halt_gc_failure_is_not_hidden_by_callers_handled_exception(trainer, monkeypatch):
    prior_enabled = gc.isenabled()
    env = FakeRace(trainer, length=1)
    maintenance_error = RuntimeError("post-halt maintenance failed")

    def failed_collect():
        assert env.halted and not gc.isenabled()
        raise maintenance_error

    monkeypatch.setattr(gc, "collect", failed_collect)
    try:
        gc.enable()
        try:
            raise ValueError("unrelated caller exception")
        except ValueError:
            with pytest.raises(RuntimeError) as failed:
                collect_rollout(trainer, env)
            assert failed.value is maintenance_error
        assert gc.isenabled() and env.halted and trainer.optimizer_steps == 0
    finally:
        (gc.enable if prior_enabled else gc.disable)()


@pytest.mark.parametrize("cross_boundary", [False, True])
def test_collector_audits_stream_epoch_and_rejects_mixed_stream_transition(trainer, cross_boundary):
    class EpochRace(FakeRace):
        def reset(self):
            observation, info = super().reset()
            return observation, {**info, "stream_epoch": 4}

        def step(self, action):
            observation, reward, terminated, truncated, info = super().step(action)
            return observation, reward, terminated, truncated, {**info, "stream_epoch": 5 if cross_boundary else 4}

        def metrics(self):
            return {"stream_epoch": 4}

    env = EpochRace(trainer)
    if cross_boundary:
        with pytest.raises(CollectionError, match="stream boundary"):
            collect_rollout(trainer, env)
        assert env.halted and trainer.optimizer_steps == 0
    else:
        rollout = collect_rollout(trainer, env)
        assert rollout.metrics["stream_epoch"] == 4
        assert all(row["decision_stream_epoch"] == row["outcome_stream_epoch"] == 4
                   for row in rollout.transitions)


class TimingRace(FakeRace):
    """Fails selected attempts after two complete, distinguishable rows."""

    def __init__(self, trainer, failure_resets=(1,)):
        super().__init__(trainer)
        self.failure_resets = set(failure_resets)
        self.failure = LiveTimingError("policy missed its 20 Hz action slot")
        self.on_failure = None
        self.reset_policies = []

    def observation(self):
        return {name: np.full(shape, 13 + 20 * self.resets + self.index, dtype=np.uint8)
                for name, shape in self.trainer.model.config.observation_shapes.items()}

    def reset(self):
        self.reset_policies.append((
            self.trainer.policy_version, self.trainer.optimizer_steps,
            {name: value.clone() for name, value in self.trainer.model.state_dict().items()},
        ))
        return super().reset()

    def step(self, action):
        if self.resets in self.failure_resets and self.index == 2:
            if self.on_failure is not None:
                self.on_failure()
            raise self.failure
        return super().step(action)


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


def test_action_metrics_use_acknowledged_changes_and_exclude_final_open_run(trainer, monkeypatch):
    import dawn_rl.live_training as module

    actions = [HCRAction.ACCELERATE] * 2 + [HCRAction.BRAKE_REVERSE] * 3 + [HCRAction.COAST] * 2
    schedules = [10.0, 10.04, 10.09, 10.15, 10.21, 10.27, 10.32]
    now, sampled = [100.0], []

    def sample(*_):
        index = len(sampled)
        sampled.append(actions[index])
        now[0] += (index + 1) / 1000
        return actions[index], -1.0, 0.0, 1.0

    monkeypatch.setattr(module, "_sample", sample)
    env = FakeRace(trainer, length=len(actions))
    original = env.step

    def step(action):
        result = original(action)
        result[-1]["scheduled_at"] = schedules[env.index - 1]
        result[-1]["control_wake_lateness_ms"] = 0.25
        result[-1]["prior_lease_remaining_at_ack_ms"] = 12.5 if env.index > 1 else None
        return result

    env.step = step
    result = collect_rollout(trainer, env, clock=lambda: now[0])
    metrics = result.metrics
    assert metrics["action_accelerate_count"] == metrics["action_coast_count"] == 2
    assert metrics["action_brake_reverse_count"] == 3
    assert metrics["action_brake_reverse_fraction"] == pytest.approx(3 / 7)
    assert metrics["action_switches"] == 2  # Initial accelerator is not a switch.
    assert metrics["action_switch_fraction"] == pytest.approx(2 / 6)
    assert metrics["observed_action_run_mean_steps"] == pytest.approx(7 / 3)
    assert metrics["action_schedule_span_seconds"] == pytest.approx(0.32)
    assert metrics["action_switches_per_second"] == pytest.approx(6.25)
    assert metrics["completed_action_runs"] == 2  # Final coast release time is unknown.
    assert metrics["completed_action_run_mean_seconds"] == pytest.approx((0.09 + 0.18) / 2)
    assert metrics["inference_samples"] == 7
    assert metrics["inference_p95_ms"] == pytest.approx(6.7)
    assert metrics["inference_p99_ms"] == pytest.approx(6.94)
    assert metrics["inference_max_ms"] == pytest.approx(7.0)
    assert result.transitions[0]["prior_lease_remaining_at_ack_ms"] is None
    assert result.transitions[1]["prior_lease_remaining_at_ack_ms"] == 12.5
    assert result.transitions[1]["control_wake_lateness_ms"] == 0.25


@pytest.mark.parametrize("schedules", [None, [10.0, None, 10.2], [10.0, 10.0, 10.2], [10.0, 9.9, 10.2]])
def test_action_metrics_do_not_invent_timing_from_incomplete_or_unordered_receipts(trainer, schedules):
    env = FakeRace(trainer, length=3)
    original = env.step

    def step(action):
        result = original(action)
        if schedules is not None:
            result[-1]["scheduled_at"] = schedules[env.index - 1]
        return result

    env.step = step
    metrics = collect_rollout(trainer, env).metrics
    assert sum(metrics[f"action_{action.name.lower()}_count"] for action in HCRAction) == 3
    assert metrics["action_schedule_span_seconds"] is None
    assert metrics["action_switches_per_second"] is None
    assert metrics["completed_action_runs"] == 0
    assert metrics["completed_action_run_mean_seconds"] is None


def test_single_action_has_no_switch_opportunity_or_known_completed_run(trainer):
    metrics = collect_rollout(trainer, FakeRace(trainer, length=1)).metrics
    assert metrics["action_switches"] == 0
    assert metrics["action_switch_fraction"] is None
    assert metrics["observed_action_run_mean_steps"] == 1
    assert metrics["completed_action_run_mean_seconds"] is None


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


@pytest.mark.parametrize("maximum,age", [(.05, 1.0), (.06, .061)])
def test_source_age_is_checked_before_inference(trainer, monkeypatch, maximum, age):
    env = FakeRace(trainer)
    reset = env.reset

    def stale():
        obs, info = reset()
        info.update(observation_captured_at=time.monotonic() - age,
                    max_frame_age_seconds=maximum, history_valid_frames=4)
        return obs, info

    env.reset = stale
    sampled = []
    monkeypatch.setattr(trainer.model, "get_action_and_value", lambda *a, **kw: sampled.append(True))
    with pytest.raises(LiveTimingError, match="stale") as failed:
        collect_rollout(trainer, env)
    assert not sampled
    assert not env.actions
    assert env.halted
    assert failed.value.halt_confirmed and failed.value.discarded_steps == 0


@pytest.mark.parametrize('state', ['unknown', 'paused', 'menu', 'terminal', None])
def test_non_gameplay_never_reaches_inference(trainer, monkeypatch, state):
    env = FakeRace(trainer)
    env.reset = lambda: (env.observation(), {'game_state': state, 'history_valid_frames': 4})
    monkeypatch.setattr(trainer.model, 'get_action_and_value',
                        lambda *a, **kw: pytest.fail('unverified input reached the model'))
    with pytest.raises(CollectionError, match='verified gameplay'):
        collect_rollout(trainer, env)
    assert env.halted and not env.actions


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


def test_timing_retry_discards_partial_data_and_preserves_policy(trainer, tmp_path):
    env = TimingRace(trainer)
    retry_preparations = []
    env.prepare_timing_retry = lambda: retry_preparations.append(env.halted)
    batches = []
    trainer.observer = lambda owner, batch, metrics: batches.append(batch)
    result = run_training(
        trainer, env, tmp_path, limits=TrainingLimits(max_updates=2, max_transitions=4, max_collection_retries=1))
    assert result["status"] == "completed" and result["stop_reason"] == "transition_limit"
    assert result["updates_completed"] == 1 and result["transitions_collected"] == 4
    assert result["discarded_rollouts"] == result["collection_retries"] == 1
    assert retry_preparations == [True]
    assert trainer.policy_version == trainer.rollouts_processed == trainer.optimizer_steps == 1
    assert trainer.transitions_processed == 4
    assert env.resets == env.halt_count == 2 and env.closed
    first, retry = env.reset_policies
    assert first[:2] == retry[:2] == (0, 0)
    assert all(torch.equal(value, retry[2][name]) for name, value in first[2].items())
    assert len(batches) == 1
    assert batches[0].observations["screen"][:, 0, 0, 0].tolist() == [53, 54, 55, 56]
    assert batches[0].rewards.tolist() == [1.0] * 4
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    discarded = [event for event in events if event["event"] == "collection_discarded"]
    assert len(discarded) == 1 and discarded[0]["discarded_steps"] == 2
    assert discarded[0]["rollout_index"] == discarded[0]["policy_version"] == 0
    assert discarded[0]["halt_confirmed"] and discarded[0]["retry_scheduled"]
    diagnostics = discarded[0]["diagnostics"]
    assert diagnostics["completed_partial_steps"] == 2
    assert sum(diagnostics[f"action_{action.name.lower()}_count"] for action in HCRAction) == 2
    assert diagnostics["inference_samples"] == 3  # Third candidate was never executed.
    assert diagnostics["inference_max_ms"] >= diagnostics["inference_p99_ms"] >= 0
    assert diagnostics["action_switches_per_second"] is None
    transitions = [event for event in events if event["event"] == "transition"]
    assert len(transitions) == 4 and {event["rollout_index"] for event in transitions} == {0}
    assert events[-1]["discarded_rollouts"] == events[-1]["collection_retries"] == 1
    checkpoint = PPOTrainer.load_checkpoint(tmp_path / "checkpoint-latest.pt")
    assert checkpoint.transitions_processed == 4 and checkpoint.policy_version == 1


@pytest.mark.parametrize("budget", [0, 3])
def test_retry_budget_is_bounded_and_never_commits_failed_rows(trainer, tmp_path, budget):
    env = TimingRace(trainer, failure_resets=range(1, 6))
    with pytest.raises(LiveTimingError, match="20 Hz"):
        run_training(trainer, env, tmp_path, limits=TrainingLimits(max_collection_retries=budget))
    state = json.loads((tmp_path / "status.json").read_text())
    assert state["status"] == "failed" and state["stop_reason"] == "collection_retry_limit"
    assert state["discarded_rollouts"] == env.resets == env.halt_count == budget + 1
    assert state["collection_retries"] == budget and env.closed
    assert state["updates_completed"] == state["transitions_collected"] == trainer.optimizer_steps == 0
    assert not state["training_started"] and not (tmp_path / "checkpoint-latest.pt").exists()
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert not any(event["event"] == "transition" for event in events)
    assert [event["retry_scheduled"] for event in events if event["event"] == "collection_discarded"] == (
        [True] * budget + [False])


def test_retry_budget_is_global_across_successful_updates_and_keeps_checkpoint(trainer, tmp_path):
    env = TimingRace(trainer, failure_resets=(1, 3))
    with pytest.raises(LiveTimingError):
        run_training(trainer, env, tmp_path, limits=TrainingLimits(max_updates=2, max_collection_retries=1))
    state = json.loads((tmp_path / "status.json").read_text())
    assert state["status"] == "failed" and state["updates_completed"] == 1
    assert state["transitions_collected"] == trainer.transitions_processed == 4
    assert state["discarded_rollouts"] == 2 and state["collection_retries"] == 1
    assert [policy[:2] for policy in env.reset_policies] == [(0, 0), (0, 0), (1, 1)]
    checkpoint = PPOTrainer.load_checkpoint(tmp_path / "checkpoint-latest.pt")
    assert checkpoint.policy_version == trainer.policy_version == 1
    assert checkpoint.transitions_processed == 4 and checkpoint.optimizer_steps == 1
    assert all(torch.equal(actual, expected)
               for actual, expected in zip(checkpoint.model.parameters(), trainer.model.parameters()))
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [event["rollout_index"] for event in events if event["event"] == "collection_discarded"] == [0, 1]


def test_failed_discard_metrics_preserve_original_timing_failure(trainer):
    env = TimingRace(trainer)

    def broken_metrics():
        assert env.halted  # Discard diagnostics are collected only after confirmed halt.
        raise RuntimeError("private third-party details")

    env.metrics = broken_metrics
    with pytest.raises(LiveTimingError, match="20 Hz") as failed:
        collect_rollout(trainer, env)
    assert failed.value.halt_confirmed
    assert failed.value.collection_diagnostics["completed_partial_steps"] == 2
    assert failed.value.collection_diagnostics["measurement_error_type"] == "RuntimeError"
    assert "private" not in json.dumps(failed.value.collection_diagnostics)


@pytest.mark.parametrize("timing_halt_failure", [False, True])
def test_failed_halt_cannot_authorize_timing_retry(trainer, tmp_path, timing_halt_failure):
    env = TimingRace(trainer)
    env.failure.halt_confirmed = True  # A prior/forged annotation is not an acknowledgement.
    if timing_halt_failure:
        failure = LiveTimingError("pause timing failure")
        failure.halt_confirmed = True

        def failed_halt():
            env.halt_count += 1
            raise failure

        env.halt = failed_halt
    else:
        env.fail_halt = True
    with pytest.raises(RuntimeError, match="pause"):
        run_training(trainer, env, tmp_path)
    state = json.loads((tmp_path / "status.json").read_text())
    assert env.resets == env.halt_count == 1 and env.closed
    assert state["status"] == "failed" and state["collection_retries"] == 0
    assert trainer.optimizer_steps == 0 and not env.failure.halt_confirmed
    assert env.failure.collection_diagnostics is None
    if timing_halt_failure:
        assert not failure.halt_confirmed


@pytest.mark.parametrize("primary,expected", [
    (LiveTimingError("observation is stale before inference"),
     {"error_type": "LiveTimingError", "reason": "stale_before_inference"}),
    (LiveEnvironmentError("invalid screen or discontinuous history during an action"),
     {"error_type": "LiveEnvironmentError", "reason": "outcome_history_invalid"}),
    (CollectionError("sampled action lacks a matching accepted control receipt"),
     {"error_type": "CollectionError", "reason": "action_receipt_mismatch"}),
    (RuntimeError("private-session-token"),
     {"error_type": "ExternalError", "reason": "external_error"}),
    (type("private-session-token", (RuntimeError,), {})("private-session-token"),
     {"error_type": "ExternalError", "reason": "external_error"}),
])
def test_halt_failure_retains_safe_prior_collection_cause_without_retry(trainer, tmp_path, primary, expected):
    env = TimingRace(trainer)
    env.failure = primary
    halt_error = LiveEnvironmentError("could not verify stopped gameplay; optimizer must not run")

    def fail_halt():
        env.halt_count += 1
        raise halt_error

    env.halt = fail_halt
    with pytest.raises(LiveEnvironmentError, match="verify stopped") as failed:
        run_training(trainer, env, tmp_path, limits=TrainingLimits(max_collection_retries=3))
    assert failed.value is halt_error
    assert halt_error.collection_failure == {
        "prior_error": expected, "phase": "action", "completed_partial_steps": 2,
        "termination_reason": None, "halt_confirmed": False,
    }
    state = json.loads((tmp_path / "status.json").read_text())
    assert state["status"] == "failed" and state["collection_retries"] == 0
    assert env.resets == env.halt_count == 1 and env.closed
    assert trainer.optimizer_steps == 0 and not (tmp_path / "checkpoint-latest.pt").exists()
    assert "private-session-token" not in json.dumps(halt_error.collection_failure)


@pytest.mark.parametrize("truncated,reason", [(False, "terminal"), (True, "environment_truncation")])
def test_halt_failure_records_normal_collection_end_without_inventing_prior_error(trainer, truncated, reason):
    env = FakeRace(trainer, length=2, truncated=truncated)
    env.fail_halt = True
    with pytest.raises(RuntimeError, match="pause unconfirmed") as failed:
        collect_rollout(trainer, env)
    assert failed.value.collection_failure == {
        "prior_error": None, "phase": "final_checks", "completed_partial_steps": 2,
        "termination_reason": reason, "halt_confirmed": False,
    }
    assert trainer.optimizer_steps == 0 and not env.halted


def test_reused_collection_exception_drops_previous_halt_context(trainer):
    env = TimingRace(trainer)
    env.failure.collection_failure = {"prior_error": {"error_type": "ExternalError"}}
    with pytest.raises(LiveTimingError) as failed:
        collect_rollout(trainer, env)
    assert failed.value is env.failure and env.halted
    assert failed.value.collection_failure == {
        "prior_error": {"error_type": "LiveTimingError", "reason": "timing_guard"},
        "phase": "action", "completed_partial_steps": 2,
        "termination_reason": None, "halt_confirmed": True,
    }


@pytest.mark.parametrize("failure", [RuntimeError("device disconnected"),
                                      LiveEnvironmentError("control rejected")])
def test_non_timing_failure_never_retries_partial_rollout(trainer, tmp_path, failure):
    env = TimingRace(trainer)
    env.failure = failure
    with pytest.raises(type(failure), match=str(failure)):
        run_training(trainer, env, tmp_path)
    state = json.loads((tmp_path / "status.json").read_text())
    assert env.resets == env.halt_count == 1 and env.closed
    assert state["status"] == "failed" and state["collection_retries"] == 0
    assert trainer.optimizer_steps == 0


@pytest.mark.parametrize("stop_kind", ["cancel", "deadline"])
def test_cancellation_or_elapsed_deadline_prevents_timing_retry(trainer, tmp_path, stop_kind):
    env = TimingRace(trainer)
    stop = threading.Event()
    now = [100.0]
    env.on_failure = stop.set if stop_kind == "cancel" else lambda: now.__setitem__(0, 106.0)
    result = run_training(trainer, env, tmp_path, limits=TrainingLimits(max_seconds=5),
                          stop_event=stop, clock=lambda: now[0])
    assert result["status"] == ("stopped" if stop_kind == "cancel" else "completed")
    assert result["stop_reason"] == ("cancelled" if stop_kind == "cancel" else "time_limit")
    assert result["discarded_rollouts"] == 1 and result["collection_retries"] == 0
    assert result["last_discard"]["retry_scheduled"] is False
    assert trainer.optimizer_steps == 0 and env.resets == env.halt_count == 1 and env.closed


@pytest.mark.parametrize("mutation", ["weights", "version", "training"])
def test_policy_mutation_during_timing_failure_is_fatal(trainer, tmp_path, mutation):
    env = TimingRace(trainer)

    def mutate():
        if mutation == "weights":
            with torch.no_grad():
                next(trainer.model.parameters()).add_(0.001)
        elif mutation == "version":
            trainer.policy_version += 1
        else:
            trainer.model.train()

    env.on_failure = mutate
    with pytest.raises(CollectionError, match="policy changed"):
        run_training(trainer, env, tmp_path)
    state = json.loads((tmp_path / "status.json").read_text())
    assert state["status"] == "failed" and state["collection_retries"] == 0
    assert env.resets == env.halt_count == 1 and env.closed
    assert trainer.optimizer_steps == 0 and not env.failure.halt_confirmed


def test_resumed_retry_counts_only_new_committed_transitions(trainer, tmp_path):
    run_training(trainer, FakeRace(trainer), tmp_path / "first", limits=TrainingLimits(max_updates=1))
    resumed = PPOTrainer.load_checkpoint(tmp_path / "first/checkpoint-latest.pt")
    env = TimingRace(resumed)
    result = run_training(resumed, env, tmp_path / "resumed",
                          limits=TrainingLimits(max_updates=1, max_collection_retries=1))
    assert result["initial_counters"]["policy_version"] == 1
    assert result["initial_counters"]["transitions_processed"] == 4
    assert result["updates_completed"] == result["discarded_rollouts"] == result["collection_retries"] == 1
    assert result["transitions_collected"] == 4 and resumed.transitions_processed == 8
    assert resumed.policy_version == 2 and [policy[:2] for policy in env.reset_policies] == [(1, 1), (1, 1)]


@pytest.mark.parametrize("config", [
    lambda: CollectorConfig(max_steps=0), lambda: CollectorConfig(max_steps=True),
    lambda: CollectorConfig(max_episode_seconds=float("nan")),
    lambda: TrainingLimits(max_updates=0), lambda: TrainingLimits(max_transitions=0),
    lambda: TrainingLimits(max_seconds=0),
    lambda: TrainingLimits(max_collection_retries=-1), lambda: TrainingLimits(max_collection_retries=101),
    lambda: TrainingLimits(max_collection_retries=True), lambda: TrainingLimits(max_collection_retries=1.0),
])
def test_invalid_limits(config):
    with pytest.raises(ValueError):
        config()
