"""Stopped synthetic contracts for same-frame overlap; no device/performance claims."""
from copy import deepcopy
from dataclasses import replace
import threading
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dawn_rl.hcr import HCRAction
from dawn_rl.hud_policy import HudImpalaActorCritic, HudPolicyConfig
from dawn_rl.live_training import CollectorConfig, collect_rollout
from dawn_rl.ppo import PPOConfig, PPOTrainer
from dawn_rl.visual_measurement_worker import VisualMeasurementWorker
from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper


def pixels(tag=1):
    frame = np.full((4, 8, 3), tag, dtype=np.uint8)
    frame.setflags(write=False)
    return frame


def metadata(sequence=1, **overrides):
    info = dict(state="gameplay", timestamp=sequence * .125, sequence_id=sequence,
                episode_id=1, stream_epoch=2, generation=3, invalidations=2,
                distance_m=100., progress_deferred=False, state_confident=True)
    info.update(overrides)
    return info


def source_identity(info):
    return tuple(info[key] for key in ("timestamp", "sequence_id", "episode_id",
                                      "stream_epoch", "generation", "invalidations"))


class EventTracker:
    def __init__(self):
        self.resets = 0
        self.updates = []
        self.remaining = {5, 49}

    def reset(self):
        self.resets += 1

    def update(self, fuel, **info):
        self.updates.append(deepcopy((fuel, info)))
        sequence = info["sequence_id"]
        if sequence in self.remaining:
            self.remaining.remove(sequence)
            return dict(timestamp=info["timestamp"], sequence_id=sequence,
                        minimum_sustained_increase=.2, confirmation_samples=3,
                        confirmation_seconds=.25)
        return None


def shaper():
    calls = []

    def fuel(frame, *, known_gameplay):
        assert known_gameplay
        calls.append(("fuel", int(frame[0, 0, 0])))
        return {"accepted": True, "fill_fraction": .6}

    def pose(frame, *, known_gameplay):
        assert known_gameplay
        tag = int(frame[0, 0, 0])
        calls.append(("pose", tag))
        return {"pose_accepted": True, "body_angle_deg": min(100., 60. + 2. * tag)}

    result = VisualRewardShaper(
        VisualRewardConfig(topple_cost_per_second=.25, topple_detector_version=2),
        fuel_estimator=fuel, pose_estimator=pose, refuel_tracker=EventTracker())
    return result, calls


def temporal_state(subject):
    state = deepcopy({key: value for key, value in vars(subject).items()
                      if key not in {"config", "fuel_estimator", "pose_estimator",
                                     "refuel_tracker", "_topple", "last_info"}})
    state["tracker"] = deepcopy(vars(subject.refuel_tracker))
    state["topple"] = deepcopy(vars(subject._topple))
    state["last_info"] = {key: deepcopy(value) for key, value in subject.last_info.items()
                          if key != "visual_measurement_ms"}
    return state


def test_measure_is_pure_and_pins_exact_immutable_source():
    subject, calls = shaper()
    info = metadata()
    frame = pixels()
    before = temporal_state(subject)
    prepared = subject.measure(frame, source_identity(info))
    assert temporal_state(subject) == before
    assert prepared.owner is subject and prepared.pixels is frame
    assert prepared.identity == source_identity(info)
    assert prepared.elapsed_ms >= 0
    assert calls == [("fuel", 1), ("pose", 1)]
    subject.observe(frame, **info, prepared_measurement=prepared)
    assert calls == [("fuel", 1), ("pose", 1)]  # No second estimator invocation.


@pytest.mark.parametrize("mismatch", [
    "timestamp", "sequence_id", "episode_id", "stream_epoch", "generation",
    "invalidations", "pixels", "owner", "terminal", "state_confident",
])
def test_wrong_prepared_source_rejects_before_temporal_mutation(mismatch):
    subject, calls = shaper()
    subject.observe(pixels(), **metadata())
    info = metadata(2)
    frame = pixels(2)
    prepared = subject.measure(frame, source_identity(info))
    if mismatch in {"timestamp", "sequence_id", "episode_id", "stream_epoch", "generation", "invalidations"}:
        info[mismatch] += 1
    elif mismatch == "pixels":
        frame = pixels(2)  # Equal bytes still are not the same pinned source.
    elif mismatch == "owner":
        prepared = replace(prepared, owner=shaper()[0])
    elif mismatch == "terminal":
        info["state"] = "terminal"
    else:
        info["state_confident"] = False
    before = temporal_state(subject)
    calls_before = list(calls)
    with pytest.raises(ValueError, match="provenance"):
        subject.observe(frame, **info, prepared_measurement=prepared)
    assert temporal_state(subject) == before
    assert calls == calls_before


def test_sync_and_prepared_rewards_match_across_deferred_stall_context_and_terminal():
    sync, sync_calls = shaper()
    prepared_subject, prepared_calls = shaper()
    costs = []
    for sequence in range(1, 85):
        info = metadata(sequence)
        if 5 <= sequence <= 7 or sequence == 49:
            info.update(distance_m=None, progress_deferred=True)
        if sequence >= 38:
            info["generation"] = 4
        if sequence >= 55:
            info["timestamp"] += .3  # One continuity break, then normal intervals.
        if sequence == 75:
            info.update(state="terminal", distance_m=None)
        if sequence >= 76:
            info["episode_id"] = 2
        frame = pixels(sequence)
        prepared = (prepared_subject.measure(frame, source_identity(info))
                    if info["state"] == "gameplay" else None)
        expected = sync.observe(frame, **info)
        actual = prepared_subject.observe(frame, **info, prepared_measurement=prepared)
        assert actual == expected
        assert temporal_state(prepared_subject) == temporal_state(sync)
        costs.append(dict(sync.last_info))
    assert sync_calls == prepared_calls
    assert any(row["reward_refuel"] > 0 for row in costs)
    assert any(row["reward_stall"] < 0 for row in costs)
    assert any(row["reward_topple_risk"] < 0 for row in costs)


@pytest.fixture
def worker_factory(monkeypatch):
    from dawn_rl import visual_measurement_worker as module
    monkeypatch.setattr(module, "request_interactive_thread_qos", lambda: {"fixture": True})
    workers = []

    def make(subject):
        worker = VisualMeasurementWorker(subject)
        workers.append(worker)
        return worker

    yield make
    for worker in workers:
        worker.close()
        assert not worker._thread.is_alive()


@pytest.mark.parametrize("bad_pixels", ["writable", "readonly_view"])
def test_worker_rejects_unowned_or_writable_source(worker_factory, bad_pixels):
    subject, _ = shaper()
    worker = worker_factory(subject)
    frame = np.zeros((4, 8, 3), dtype=np.uint8)
    if bad_pixels == "readonly_view":
        frame = frame.view()  # Writable owner can still change bytes under this view.
        frame.setflags(write=False)
    with pytest.raises(ValueError, match="immutable|owned"):
        worker.submit(frame, source_identity(metadata()))


def test_worker_allows_one_active_job_and_preserves_source_ownership(worker_factory):
    entered, release = threading.Event(), threading.Event()
    main_thread = threading.get_ident()
    subject, _ = shaper()
    original = subject.measure
    observed_threads = []

    def blocked(frame, identity):
        observed_threads.append(threading.get_ident())
        entered.set()
        assert release.wait(2)
        return original(frame, identity)

    subject.measure = blocked
    worker = worker_factory(subject)
    frame = pixels()
    identity = source_identity(metadata())
    first = worker.submit(frame, identity)
    try:
        assert entered.wait(1)
        assert first.cancel() is False  # Running work cannot relinquish ownership.
        with pytest.raises(RuntimeError, match="active"):
            worker.submit(pixels(2), source_identity(metadata(2)))
    finally:
        release.set()
    result = first.result(timeout=1)
    assert result.pixels is frame and result.identity == identity
    assert observed_threads and observed_threads[0] != main_thread
    second_frame = pixels(2)
    second = worker.submit(second_frame, source_identity(metadata(2))).result(timeout=1)
    assert second.pixels is second_frame
    worker.close()
    with pytest.raises(RuntimeError, match="closed"):
        worker.submit(frame, identity)


def test_estimator_exception_reaches_exact_future_without_reward_mutation(worker_factory):
    subject, _ = shaper()
    before = temporal_state(subject)

    def broken(*args, **kwargs):
        raise ValueError("fixture estimator failure")

    subject.fuel_estimator = broken
    worker = worker_factory(subject)
    pending = worker.submit(pixels(), source_identity(metadata()))
    with pytest.raises(ValueError, match="fixture estimator failure"):
        pending.result(timeout=1)
    assert temporal_state(subject) == before


def test_worker_close_has_finite_join_and_reports_unfinished_work(worker_factory, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    subject, _ = shaper()
    original = subject.measure

    def blocked(frame, identity):
        entered.set()
        assert release.wait(2)
        return original(frame, identity)

    subject.measure = blocked
    worker = worker_factory(subject)
    pending = worker.submit(pixels(), source_identity(metadata()))
    assert entered.wait(1)
    original_join = worker._thread.join
    joins = []
    monkeypatch.setattr(worker._thread, "join", lambda timeout=None: joins.append(timeout))
    try:
        with pytest.raises(RuntimeError, match="did not stop"):
            worker.close()
        assert joins == [1.0]
    finally:
        release.set()
        monkeypatch.setattr(worker._thread, "join", original_join)
        original_join(timeout=1)
    assert pending.result(timeout=1).identity == source_identity(metadata())


@pytest.fixture
def trainer():
    prior_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = HudImpalaActorCritic(HudPolicyConfig(
        image_height=16, image_width=32, depths=(4, 8, 8),
        embedding_dim=32, hidden_dim=16, hud_embedding_dim=8,
        fuel_height=8, fuel_width=32, rpm_height=16, rpm_width=16))
    result = PPOTrainer(model, PPOConfig(epochs=1, minibatch_size=8, target_kl=None))
    result.model.eval()
    yield result
    torch.set_num_threads(prior_threads)


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now


class SyntheticRace:
    def __init__(self, trainer, clock, *, length=4, tail_delay=0., truncated=False):
        self.trainer, self.clock = trainer, clock
        self.length, self.tail_delay, self.truncated = length, tail_delay, truncated
        self.index = 0
        self.halted = False
        self.actions = []
        self.callback_rng = []
        self.failure_after_callback = False

    def observation(self):
        return {name: np.full(shape, 13 + self.index, dtype=np.uint8)
                for name, shape in self.trainer.model.config.observation_shapes.items()}

    def reset(self):
        self.index = 0
        self.halted = False
        return self.observation(), {}

    def outcome(self, action, callback=None):
        assert not self.halted and isinstance(action, HCRAction)
        self.actions.append(action)
        self.index += 1
        self.clock.now += .01
        done = self.index >= self.length
        terminal = done and not self.truncated
        truncated = done and self.truncated
        info = {"action_accepted": True, "executed_action": int(action), "distance_m": float(self.index)}
        observation = self.observation()
        if callback is not None and not terminal:
            before = torch.get_rng_state().clone()
            callback(observation, info)
            self.callback_rng.append((before, torch.get_rng_state().clone()))
            if self.failure_after_callback:
                raise RuntimeError("fixture failure after pure forward")
        self.clock.now += self.tail_delay
        return observation, 1., terminal, truncated, info

    def step(self, action):
        return self.outcome(action)

    def halt(self):
        self.halted = True


class OverlapRace(SyntheticRace):
    def step_with_outcome_callback(self, action, callback):
        return self.outcome(action, callback)


def assert_same_batch(left, right):
    for name in ("actions", "rewards", "values", "old_log_probs", "next_values", "terminated", "truncated"):
        assert torch.equal(getattr(left.batch, name), getattr(right.batch, name)), name
    for key in left.batch.observations:
        assert torch.equal(left.batch.observations[key], right.batch.observations[key])
    assert left.batch.policy_version == right.batch.policy_version


def test_pure_forward_then_delayed_distribution_is_identical_and_draws_once(trainer):
    observations = {name: torch.full((1, *shape), 31, dtype=torch.uint8)
                    for name, shape in trainer.model.config.observation_shapes.items()}
    torch.manual_seed(553)
    with torch.inference_mode():
        expected = trainer.model.get_action_and_value(observations)
    expected_rng = torch.get_rng_state().clone()
    torch.manual_seed(553)
    before = torch.get_rng_state().clone()
    with torch.inference_mode():
        logits, values = trainer.model(observations)
        assert torch.equal(before, torch.get_rng_state())
        actual = trainer.model.get_action_and_value_from_output(logits, values)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    assert torch.equal(expected_rng, torch.get_rng_state())


@pytest.mark.parametrize("cutoff", ["terminal", "environment_truncation", "rollout_limit", "time_limit"])
def test_collector_overlap_matches_sync_rows_and_rng_at_each_boundary(trainer, cutoff):
    kwargs = dict(length=4, truncated=cutoff == "environment_truncation")
    config = CollectorConfig(max_steps=2 if cutoff == "rollout_limit" else 8, max_episode_seconds=1.)
    if cutoff == "time_limit":
        kwargs["tail_delay"] = 1.1  # Deadline is crossed AFTER the early pure forward.
    sync_clock, overlap_clock = Clock(), Clock()
    sync = SyntheticRace(trainer, sync_clock, **kwargs)
    overlap = OverlapRace(trainer, overlap_clock, **kwargs)
    torch.manual_seed(991)
    expected = collect_rollout(trainer, sync, config, clock=sync_clock)
    expected_rng = torch.get_rng_state().clone()
    torch.manual_seed(991)
    actual = collect_rollout(trainer, overlap, config, clock=overlap_clock)
    assert_same_batch(actual, expected)
    assert actual.metrics["termination_reason"] == expected.metrics["termination_reason"]
    assert overlap.actions == sync.actions
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert overlap.callback_rng
    assert all(torch.equal(before, after) for before, after in overlap.callback_rng)
    assert overlap.halted and sync.halted
    assert trainer.policy_version == trainer.optimizer_steps == 0
    if cutoff == "time_limit":
        assert len(overlap.actions) == 1
        assert actual.batch.truncated.tolist() == [True]
        assert actual.batch.terminated.tolist() == [False]


def test_failure_after_pure_forward_discards_and_halts_without_extra_draw(trainer):
    clock = Clock()
    env = OverlapRace(trainer, clock)
    env.failure_after_callback = True
    torch.manual_seed(112)
    observation, _ = env.reset()
    with torch.inference_mode():
        trainer.model.get_action_and_value({key: torch.from_numpy(value).unsqueeze(0)
                                           for key, value in observation.items()})
    rng_after_only_initial_draw = torch.get_rng_state().clone()
    torch.manual_seed(112)
    with pytest.raises(RuntimeError, match="fixture failure after pure forward") as caught:
        collect_rollout(trainer, env, clock=clock)
    assert env.halted and len(env.actions) == 1
    assert caught.value.discarded_steps == 0 and caught.value.halt_confirmed
    assert torch.equal(torch.get_rng_state(), rng_after_only_initial_draw)
    assert trainer.policy_version == trainer.optimizer_steps == 0


def test_environment_rejects_mismatched_preparation_before_base_progress_changes():
    from dawn_rl.live_env import LiveRaceEnv, RaceSnapshot
    from dawn_rl.race_vision import ProgressReward, RaceReading
    visual, _ = shaper()
    env = LiveRaceEnv.__new__(LiveRaceEnv)
    env.visual_reward = visual
    env.reward = ProgressReward(distance_scale=.1, terminal_penalty=-5.)
    env.reward.reset(RaceReading("gameplay", 100., 1.), 0.)
    env._episode, env._stream_epoch = 1, 2
    env._visual_reward_info = {"previous": "intact"}
    frame = pixels(2)
    snapshot = RaceSnapshot(
        images=None, reading=RaceReading("gameplay", 103., 1., state_confidence=1.),
        captured_at=.25, received_at=.251, sequence_id=2, generation=3,
        invalidations=2, valid_frames=4, published_at=.252, diagnostic_pixels=frame)
    prepared = visual.measure(frame, source_identity(metadata(1)))  # Old source.
    base_before, visual_before = deepcopy(vars(env.reward)), temporal_state(visual)
    with pytest.raises(ValueError, match="provenance"):
        env._advance_reward(snapshot, prepared_measurement=prepared)
    assert vars(env.reward) == base_before
    assert temporal_state(visual) == visual_before
    assert env._visual_reward_info == {"previous": "intact"}


@pytest.mark.parametrize("changed", [
    "image_object", "observation_captured_at", "source_sequence_id", "stream_epoch",
    "observation_generation", "history_invalidations", "history_valid_frames",
    "history_frame_timestamps", "history_frame_sequence_ids",
    "max_frame_age_seconds", "episode_id", "game_state",
])
def test_collector_rejects_returned_outcome_different_from_early_forward(trainer, changed):
    from dawn_rl.live_training import CollectionError

    class MismatchRace(OverlapRace):
        def step_with_outcome_callback(self, action, callback):
            observation, reward, terminal, truncated, info = self.outcome(action, callback)
            if changed == "image_object":
                observation = {name: value.copy() for name, value in observation.items()}
            else:
                info[changed] = ([1, 2, 3, 4] if changed.startswith("history_frame_") else 7)
            return observation, reward, terminal, truncated, info

    clock = Clock()
    env = MismatchRace(trainer, clock)
    with pytest.raises(CollectionError, match="another (image object|outcome)") as caught:
        collect_rollout(trainer, env, clock=clock)
    assert env.halted and caught.value.discarded_steps == 0
    assert trainer.policy_version == trainer.optimizer_steps == 0
    assert len(env.actions) == 1


class MeasuredInputRace(SyntheticRace):
    """Controlled input age; model execution advances the independent host clock."""
    input_age = .035

    def outcome(self, action, callback=None):
        assert not self.halted
        self.actions.append(action)
        self.index += 1
        self.clock.now += .01
        done = self.index >= self.length
        terminal, truncated = done and not self.truncated, done and self.truncated
        info = dict(action_accepted=True, executed_action=int(action), distance_m=float(self.index),
                    observation_captured_at=self.clock.now - self.input_age,
                    max_frame_age_seconds=.08, history_valid_frames=4)
        self.last_capture = info["observation_captured_at"]
        observation = self.observation()
        if callback is not None and not terminal:
            before = torch.get_rng_state().clone()
            callback(observation, info)
            self.callback_rng.append((before, torch.get_rng_state().clone()))
        return observation, 1., terminal, truncated, info


class MeasuredOverlapRace(MeasuredInputRace):
    def step_with_outcome_callback(self, action, callback):
        return self.outcome(action, callback)


@pytest.mark.parametrize("bootstrap", [False, True])
def test_fresh_model_input_can_finish_at_95ms_with_sync_equivalent_rows_and_rng(
        trainer, monkeypatch, bootstrap):
    active = []
    observed_ages = []
    original_forward = trainer.model.forward

    def slow_forward(observation):
        tag = int(observation["screen"].flatten()[0])
        before = active[0].clock.now
        result = original_forward(observation)
        if tag >= 14:
            active[0].clock.now += .060
            captured = active[0].last_capture
            observed_ages.append((before-captured, active[0].clock.now-captured))
        return result

    monkeypatch.setattr(trainer.model, "forward", slow_forward)
    kwargs = dict(length=1 if bootstrap else 2, truncated=bootstrap)
    sync, overlap = MeasuredInputRace(trainer, Clock(), **kwargs), MeasuredOverlapRace(trainer, Clock(), **kwargs)
    active[:] = [sync]
    torch.manual_seed(1301)
    expected = collect_rollout(trainer, sync, clock=sync.clock)
    expected_rng = torch.get_rng_state().clone()
    active[:] = [overlap]
    torch.manual_seed(1301)
    actual = collect_rollout(trainer, overlap, clock=overlap.clock)
    assert_same_batch(actual, expected)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert len(observed_ages) == 2
    for before, after in observed_ages:
        assert before == pytest.approx(.035) and after == pytest.approx(.095)
        assert before < .080 < after
    assert all(torch.equal(before, after) for before, after in overlap.callback_rng)
    assert actual.metrics["termination_reason"] == expected.metrics["termination_reason"]
    if bootstrap:
        # The only RNG use is the initial action; cached bootstrap draws nothing.
        torch.manual_seed(1301)
        with torch.inference_mode():
            original_observation = {name: torch.full((1, *shape), 13, dtype=torch.uint8)
                                    for name, shape in trainer.model.config.observation_shapes.items()}
            trainer.model.get_action_and_value(original_observation)
        assert torch.equal(torch.get_rng_state(), expected_rng)
        assert actual.batch.truncated.tolist() == [True]
        assert actual.batch.terminated.tolist() == [False]


@pytest.mark.parametrize("overlap", [False, True])
def test_model_input_already_81ms_old_is_rejected_before_any_outcome_forward(
        trainer, monkeypatch, overlap):
    from dawn_rl.live_env import LiveTimingError
    original_forward = trainer.model.forward
    outcome_forwards = []

    def watched_forward(observation):
        if int(observation["screen"].flatten()[0]) >= 14:
            outcome_forwards.append(1)
        return original_forward(observation)

    monkeypatch.setattr(trainer.model, "forward", watched_forward)
    env_type = MeasuredOverlapRace if overlap else MeasuredInputRace
    env = env_type(trainer, Clock())
    env.input_age = .081
    with pytest.raises(LiveTimingError, match="stale before inference") as caught:
        collect_rollout(trainer, env, clock=env.clock)
    assert outcome_forwards == []
    assert env.halted and caught.value.discarded_steps == 0
    assert len(env.actions) == 1


def test_cancellation_after_early_forward_discards_before_action_sampling(trainer):
    from dawn_rl.live_training import CollectionCancelled
    stop = threading.Event()

    class CancelRace(OverlapRace):
        def step_with_outcome_callback(self, action, callback):
            result = self.outcome(action, callback)
            stop.set()
            return result

    clock = Clock()
    env = CancelRace(trainer, clock)
    with pytest.raises(CollectionCancelled) as caught:
        collect_rollout(trainer, env, stop_event=stop, clock=clock)
    assert caught.value.discarded_steps == 0 and env.halted
    assert len(env.actions) == 1
    assert trainer.policy_version == trainer.optimizer_steps == 0
    assert torch.equal(*env.callback_rng[0])


@pytest.fixture
def direct_environment(monkeypatch):
    """The real step implementation with a deterministic source and host clock."""
    from collections import deque
    from dawn_rl import live_env as module
    from dawn_rl.live_env import LiveEnvConfig, LiveRaceEnv, RaceControls, RaceSnapshot
    from dawn_rl.race_vision import ProgressReward, RaceReading
    from dawn_rl.realtime import TimingConfig
    now = [100.]
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(module, "_wait_until", lambda deadline: now.__setitem__(0, max(now[0], deadline)))
    images = {"screen": np.zeros((12, 4, 8), dtype=np.uint8)}

    def snapshot(sequence, captured):
        return RaceSnapshot(
            images=images, reading=RaceReading("gameplay", float(sequence), 1., state_confidence=1.),
            captured_at=captured, received_at=captured + .001, sequence_id=sequence,
            generation=1, valid_frames=4, published_at=captured + .002,
            diagnostic_pixels=pixels(sequence))

    class Capture:
        current = snapshot(1, 99.98)

        def latest(self, *, after_sequence=-1, timeout=.25):
            if after_sequence >= 0:
                now[0] = 100.195
                self.current = snapshot(2, 100.190)
            return self.current

    class Transport:
        def __init__(self):
            self.applied = []
            self.releases = 0

        def apply(self, action, **metadata):
            self.applied.append((action, metadata))
            now[0] += .001
            return {"accepted": True, "applied_action": int(action),
                    "accepted_at": now[0], "lease_expirations": 0}

        def release(self):
            self.releases += 1

    env = LiveRaceEnv.__new__(LiveRaceEnv)
    env.capture, env.transport = Capture(), Transport()
    env.reward = ProgressReward(distance_scale=.1, terminal_penalty=-5.)
    env.reward.reset(env.capture.current.reading, env.capture.current.captured_at)
    env.visual_reward = shaper()[0]
    env.controls = RaceControls()
    env.config = LiveEnvConfig(max_episode_seconds=180., max_visual_selection_age_seconds=.04)
    env.timing = TimingConfig(capture_hz=60., history_hz=30., control_hz=10.,
                             max_frame_age_seconds=.08, max_action_age_seconds=.25)
    env._transport_factory, env._stream_epoch = None, 0
    env._failure_diagnostics = env._failure_frames = None
    env._decision = env.capture.current
    env._episode, env._episode_started, env._next_tick = 1, 100., 100.1
    env._halted = env._closed = env._closing = env._stream_retired = False
    env._clock_renewal_pending = False
    env._held_action, env._held_until, env._lease_expirations = HCRAction.COAST, 0., None
    env._actions = deque()
    env._last_outcome_capture = None
    return SimpleNamespace(env=env, now=now, snapshot=snapshot)


@pytest.mark.parametrize("final_truncation", [False, True])
def test_real_step_allows_fresh_final_bootstrap_beyond_slot_but_blocks_next_dispatch(
        direct_environment, worker_factory, final_truncation):
    from dawn_rl.live_env import LiveTimingError
    h = direct_environment
    if final_truncation:
        h.env.config = replace(h.env.config, max_episode_seconds=.2)
    entered, release = threading.Event(), threading.Event()
    main_thread = threading.get_ident()
    tracker_threads = []
    original_fuel = h.env.visual_reward.fuel_estimator
    original_update = h.env.visual_reward.refuel_tracker.update

    def blocked_fuel(frame, **kwargs):
        assert threading.get_ident() != main_thread
        entered.set()
        assert release.wait(1)
        return original_fuel(frame, **kwargs)

    def committed_tracker(*args, **kwargs):
        tracker_threads.append(threading.get_ident())
        return original_update(*args, **kwargs)

    h.env.visual_reward.fuel_estimator = blocked_fuel
    h.env.visual_reward.refuel_tracker.update = committed_tracker
    h.env._visual_worker = worker_factory(h.env.visual_reward)
    callbacks = []

    def inference_callback(observation, info):
        assert threading.get_ident() == main_thread and entered.wait(1)
        assert h.env.reward.distance_m == 1.  # Temporal commit still awaits join.
        callbacks.append((observation, info))
        h.now[0] = 100.220  # Past100.2slot, source still only30msold.
        release.set()

    try:
        observation, reward, terminal, truncated, info = h.env.step_with_outcome_callback(
            HCRAction.ACCELERATE, inference_callback)
    finally:
        release.set()
    assert not terminal and truncated is final_truncation
    assert reward == pytest.approx(.1)
    assert tracker_threads == [main_thread]
    assert callbacks[0][0] is observation
    assert callbacks[0][1]["source_sequence_id"] == info["source_sequence_id"] == 2
    assert h.env._next_tick == pytest.approx(100.2)
    assert h.now[0] - info["observation_captured_at"] < .08
    assert len(h.env.transport.applied) == 1
    if final_truncation:
        assert info["truncation_reason"] == "episode_time_limit"
        assert h.env._decision is None and h.env.transport.releases == 1
    else:
        with pytest.raises(LiveTimingError, match="missed its 10 Hz action slot"):
            h.env.step(HCRAction.ACCELERATE)
        assert len(h.env.transport.applied) == 1  # No second control command.
        assert h.env.transport.releases == 1


def test_copy_that_exhausts_source_age_is_rejected_before_pure_forward(trainer, monkeypatch):
    from dawn_rl import live_training as module
    from dawn_rl.live_env import LiveTimingError
    clock = Clock()
    images_calls = []
    forward_calls = []
    original_images = module._images

    class FreshnessRace(OverlapRace):
        def step_with_outcome_callback(self, action, callback):
            def observed(observation, info):
                info.update(observation_captured_at=self.clock.now - .01,
                            max_frame_age_seconds=.08, history_valid_frames=4)
                callback(observation, info)
            return self.outcome(action, observed)

    def slow_outcome_copy(*args, **kwargs):
        images_calls.append(1)
        result = original_images(*args, **kwargs)
        if len(images_calls) == 2:
            clock.now += .09
        return result

    def forbidden_forward(*args, **kwargs):
        forward_calls.append(1)
        raise AssertionError("stale outcome reached pure forward")

    monkeypatch.setattr(module, "_images", slow_outcome_copy)
    monkeypatch.setattr(module, "_forward", forbidden_forward)
    env = FreshnessRace(trainer, clock)
    with pytest.raises(LiveTimingError, match="stale before inference") as caught:
        collect_rollout(trainer, env, clock=clock)
    assert len(images_calls) == 2 and forward_calls == []
    assert env.halted and caught.value.discarded_steps == 0
    assert len(env.actions) == 1


def test_estimator_owned_timeout_error_is_not_relabelled_as_freshness_timeout(
        direct_environment, worker_factory):
    h = direct_environment
    marker = TimeoutError("fixture estimator internal timeout")

    def broken_fuel(*args, **kwargs):
        raise marker

    h.env.visual_reward.fuel_estimator = broken_fuel
    h.env._visual_worker = worker_factory(h.env.visual_reward)
    with pytest.raises(TimeoutError) as caught:
        h.env.step_with_outcome_callback(HCRAction.ACCELERATE, lambda *_: None)
    assert caught.value is marker
    assert h.env.reward.distance_m == 1.
    assert h.env._decision is None and h.env.transport.releases == 1


def test_actual_worker_wait_timeout_stops_before_reward_commit(direct_environment, worker_factory):
    from dawn_rl.live_env import LiveTimingError
    h = direct_environment
    entered, release = threading.Event(), threading.Event()
    original = h.env.visual_reward.fuel_estimator

    def blocked_fuel(frame, **kwargs):
        entered.set()
        assert release.wait(1)
        return original(frame, **kwargs)

    h.env.visual_reward.fuel_estimator = blocked_fuel
    h.env._visual_worker = worker_factory(h.env.visual_reward)

    def callback(*_):
        assert entered.wait(1)

    try:
        with pytest.raises(LiveTimingError, match="exceeded bounded job wait"):
            h.env.step_with_outcome_callback(HCRAction.ACCELERATE, callback)
    finally:
        release.set()
    assert h.env.reward.distance_m == 1.
    assert h.env._decision is None and h.env.transport.releases == 1


@pytest.mark.parametrize("dispatch", ["allowed", "slot_expired", "lease_expired"])
def test_real_dispatch_keeps_independent_slot_and_lease_after_valid_slow_forward(
        direct_environment, worker_factory, trainer, dispatch):
    from dawn_rl.live_env import LiveTimingError
    from dawn_rl.live_training import _forward, _images
    h = direct_environment
    if dispatch == "lease_expired":
        # Prior inference can leave a legal dispatch just40ms of held-input
        # lifetime; that bound remains distinct from the next100ms slot.
        h.env.capture.current = replace(h.env.capture.current, captured_at=99.890)
        h.env._decision = h.env.capture.current
    captured_observations = []

    def latest(*, after_sequence=-1, timeout=.25):
        if after_sequence >= 0:
            first_outcome = len(captured_observations) == 0
            sequence = 2 if first_outcome else 3
            captured = 100.100 if first_outcome else 100.200
            h.now[0] = 100.135 if first_outcome else 100.205
            full_images = {name: np.full(shape, 13+sequence, dtype=np.uint8)
                           for name, shape in trainer.model.config.observation_shapes.items()}
            h.env.capture.current = replace(h.snapshot(sequence, captured), images=full_images)
            captured_observations.append(h.env.capture.current)
        return h.env.capture.current

    h.env.capture.latest = latest
    h.env._visual_worker = worker_factory(h.env.visual_reward)
    input_and_output_age = []

    def actual_forward(observation, info):
        captured = info["observation_captured_at"]
        input_age = h.now[0]-captured
        assert input_age == pytest.approx(.035) and input_age < .080
        _forward(trainer, _images(observation, trainer))
        h.now[0] += .070 if dispatch == "slot_expired" else .060
        input_and_output_age.append((input_age, h.now[0]-captured))

    _, _, terminal, truncated, _ = h.env.step_with_outcome_callback(
        HCRAction.ACCELERATE, actual_forward)
    assert not terminal and not truncated
    assert input_and_output_age[0][1] > .080
    assert len(h.env.transport.applied) == 1
    if dispatch == "allowed":
        assert h.now[0] < h.env._next_tick and h.now[0] < h.env._held_until
        _, _, terminal, truncated, _ = h.env.step(HCRAction.ACCELERATE)
        assert not terminal and not truncated
        assert len(h.env.transport.applied) == 2
        assert h.env.transport.releases == 0
    else:
        message = ("missed its 10 Hz action slot" if dispatch == "slot_expired"
                   else "previous held-action lease expired between decisions")
        with pytest.raises(LiveTimingError, match=message):
            h.env.step(HCRAction.ACCELERATE)
        assert len(h.env.transport.applied) == 1
        assert h.env.transport.releases == 1
