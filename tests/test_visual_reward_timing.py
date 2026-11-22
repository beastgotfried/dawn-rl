"""Deterministic step-clock regressions; no device, threads, or real-time sleeps."""
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from dawn_rl.hcr import HCRAction
from dawn_rl.live_env import (LiveEnvConfig, LiveRaceEnv, LiveTimingError,
                              RaceControls, RaceSnapshot, TerminalBeforeDispatch)
from dawn_rl.race_vision import ProgressReward, RaceReading
from dawn_rl.realtime import TimingConfig
from dawn_rl.visual_reward import VisualRewardConfig, VisualRewardShaper


class RecordingReward(ProgressReward):
    def __init__(self):
        super().__init__(distance_scale=.1, terminal_penalty=-5.)
        self.advanced = []

    def advance(self, reading, timestamp):
        self.advanced.append((reading.state, reading.distance_m, timestamp))
        return super().advance(reading, timestamp)


class RecordingTracker:
    def __init__(self):
        self.advanced = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def update(self, fuel, **metadata):
        self.advanced.append(metadata['sequence_id'])
        return None


@pytest.fixture
def make_env(monkeypatch):
    def build(*, shaping=True, max_frame_age=.04, frame_timeout=.25, shaping_seconds=.010855):
        from dawn_rl import live_env as module
        now = [100.]
        monkeypatch.setattr(module, 'time', SimpleNamespace(
            monotonic=lambda: now[0], sleep=lambda delay: now.__setitem__(0, now[0] + delay)))
        monkeypatch.setattr(module, '_wait_until', lambda deadline: now.__setitem__(0, max(now[0], deadline)))
        images = {'screen': np.zeros((12, 4, 8), np.uint8),
                  'fuel': np.zeros((3, 2, 4), np.uint8),
                  'rpm': np.zeros((3, 4, 4), np.uint8)}

        def snapshot(sequence, captured, *, state='gameplay'):
            pixels = np.full((2, 2, 3), sequence, dtype=np.uint8)
            pixels.setflags(write=False)
            terminal = state == 'terminal'
            return RaceSnapshot(images=None if terminal else images,
                                reading=RaceReading(state, None if terminal else float(sequence), 1.,
                                                    'crash' if terminal else None),
                                captured_at=captured, received_at=captured + .001,
                                sequence_id=sequence, generation=2 if terminal else 1,
                                valid_frames=0 if terminal else 4, published_at=captured + .002,
                                diagnostic_pixels=pixels)

        class Capture:
            def __init__(self):
                self.current = snapshot(1, 99.98)
                self.reads = []
                self.outcome = None

            def latest(self, *, after_sequence=-1, timeout=.25):
                if after_sequence < 0:
                    return self.current
                self.reads.append((after_sequence, timeout, now[0]))
                assert self.outcome is not None
                return self.outcome(after_sequence, timeout)

        class Pedals:
            def __init__(self):
                self.applied = []
                self.releases = 0

            def apply(self, action, **metadata):
                self.applied.append((action, metadata.copy()))
                now[0] += .001
                return {'accepted': True, 'applied_action': int(action),
                        'accepted_at': now[0], 'lease_expirations': 0}

            def release(self):
                self.releases += 1

        fuel_calls, pose_calls = [], []
        tracker = RecordingTracker()

        def fuel(pixels, *, known_gameplay):
            assert known_gameplay
            fuel_calls.append(int(pixels[0, 0, 0]))
            now[0] += shaping_seconds / 2
            return {'accepted': True, 'fill_fraction': .5}

        def pose(pixels, *, known_gameplay):
            assert known_gameplay
            pose_calls.append(int(pixels[0, 0, 0]))
            now[0] += shaping_seconds / 2
            return {'pose_accepted': True, 'body_angle_deg': 0.}

        visual = VisualRewardShaper(VisualRewardConfig(), fuel_estimator=fuel,
                                    pose_estimator=pose, refuel_tracker=tracker)
        env = LiveRaceEnv.__new__(LiveRaceEnv)
        env.transport, env.capture = Pedals(), Capture()
        env.reward = RecordingReward()
        env.visual_reward = visual if shaping else None
        env.controls = RaceControls()
        env.config = LiveEnvConfig(frame_timeout_seconds=frame_timeout)
        env.timing = TimingConfig(capture_hz=60., history_hz=30., control_hz=10.,
                                  max_frame_age_seconds=max_frame_age, max_action_age_seconds=.2)
        env._transport_factory, env._stream_epoch, env._failure_diagnostics = None, 0, None
        env._failure_frames = None
        env._decision = env.capture.current
        env.reward.reset(env._decision.reading, env._decision.captured_at)
        env._episode, env._episode_started, env._next_tick = 1, 100., 100.1
        env._halted = env._closed = False
        env._closing = False
        env._stream_retired = False
        env._clock_renewal_pending = False
        env._held_action, env._held_until, env._lease_expirations = HCRAction.COAST, 0., None
        env._actions = deque()
        env._last_outcome_capture = None
        return SimpleNamespace(env=env, now=now, snapshot=snapshot, tracker=tracker,
                               fuel_calls=fuel_calls, pose_calls=pose_calls)
    return build


@pytest.mark.parametrize('age', [.028, .032, .032329])
@pytest.mark.parametrize('shaping', [False, True])
def test_only_shaped_gameplay_skips_28_to_32_ms_source_before_advancing_reward(make_env, age, shaping):
    h = make_env(shaping=shaping)
    seen = []

    def outcome(after_sequence, timeout):
        h.now[0] += .006
        sequence = after_sequence + 1
        sample_age = age if not seen else .005
        frame = h.snapshot(sequence, h.now[0] - sample_age)
        seen.append(frame)
        return frame

    h.env.capture.outcome = outcome
    observation, reward, terminal, truncated, info = h.env.step(HCRAction.ACCELERATE)
    chosen = 3 if shaping else 2
    assert info['source_sequence_id'] == chosen
    assert reward == pytest.approx(.1 * (chosen - 1))
    assert not terminal and not truncated
    assert len(h.env.reward.advanced) == 1
    assert h.env.reward.advanced[0][1] == float(chosen)
    assert [read[0] for read in h.env.capture.reads] == ([1, 2] if shaping else [1])
    assert h.fuel_calls == h.pose_calls == h.tracker.advanced == ([3] if shaping else [])
    assert h.env._decision is seen[-1]
    assert observation['screen'].shape == (12, 4, 8)
    assert info['max_frame_age_seconds'] == .04  # Existing collector guard is unchanged.
    assert info['action_lease_expires_at'] == pytest.approx(100.18)
    assert len(h.env.transport.applied) == 1
    if shaping:
        assert h.env.capture.reads[1][1] == pytest.approx(100.18 - 100.106)
        assert h.now[0] - info['observation_captured_at'] == pytest.approx(.005 + .010855)
        assert h.now[0] - info['observation_captured_at'] < .04


def test_shaping_reserve_never_relaxes_an_already_stricter_frame_age_limit(make_env):
    h = make_env(max_frame_age=.01, shaping_seconds=.002)
    count = [0]

    def outcome(after_sequence, timeout):
        count[0] += 1
        h.now[0] += .002
        return h.snapshot(after_sequence + 1, h.now[0] - (.015625 if count[0] == 1 else .003))

    h.env.capture.outcome = outcome
    _, _, _, _, info = h.env.step(HCRAction.ACCELERATE)
    assert info['source_sequence_id'] == 3
    assert info['max_frame_age_seconds'] == .01
    assert h.tracker.advanced == h.fuel_calls == h.pose_calls == [3]


def test_visual_reserve_does_not_rewrite_general_40_ms_freshness_guard(make_env):
    h = make_env(shaping=True)
    h.env._fresh(h.snapshot(2, h.now[0] - .032))
    with pytest.raises(LiveTimingError, match='stale'):
        h.env._fresh(h.snapshot(2, h.now[0] - .041))
    assert h.env.timing.max_frame_age_seconds == .04


def test_authorized_10hz_headroom_handles_observed_visual_spike_without_extending_lease(make_env):
    h = make_env(max_frame_age=.08, shaping_seconds=.032791958)
    h.env.config = replace(h.env.config, max_visual_selection_age_seconds=.04)
    h.env.capture.outcome = lambda sequence, timeout: h.snapshot(
        sequence+1, h.now[0]-.026529786)
    _, _, terminated, truncated, info = h.env.step(HCRAction.ACCELERATE)
    h.now[0] += .000884458  # Recorded post-measurement bookkeeping/copy allowance.
    age = h.now[0]-info['observation_captured_at']
    assert .060 < age < .080
    h.env._fresh(h.env._decision)
    assert not terminated and not truncated
    assert info['action_lease_expires_at'] == pytest.approx(100.18)
    assert h.env._next_tick == pytest.approx(100.2)
    h.now[0] += .003250458+.001130625  # Measured previous inference and ACK cost.
    assert h.now[0] < info['action_lease_expires_at'] < h.env._next_tick
    with pytest.raises(LiveTimingError, match='stale'):
        h.env._fresh(h.snapshot(99, h.now[0]-.080001))


@pytest.mark.parametrize('deadline_kind,action,frame_timeout,expected_deadline', [
    ('lease', HCRAction.ACCELERATE, .25, 100.18),
    ('next_tick', HCRAction.COAST, .25, 100.2),
    ('frame_timeout', HCRAction.ACCELERATE, .01, 100.11),
])
def test_unavailable_reserved_freshness_exhausts_original_budget_without_lease_extension(
        make_env, deadline_kind, action, frame_timeout, expected_deadline):
    h = make_env(frame_timeout=frame_timeout)

    def outcome(after_sequence, timeout):
        h.now[0] += min(.015, timeout)
        return h.snapshot(after_sequence + 1, h.now[0] - .032329)

    h.env.capture.outcome = outcome
    with pytest.raises(LiveTimingError, match='no post-action observation'):
        h.env.step(action)
    assert h.now[0] == pytest.approx(expected_deadline)
    assert h.env.reward.advanced == h.tracker.advanced == h.fuel_calls == h.pose_calls == []
    assert len(h.env.transport.applied) == 1
    assert h.env.transport.applied[0][1]['expires_at'] == pytest.approx(100.18)
    assert h.env.transport.releases == 1
    assert h.env._decision is None
    assert h.env._held_action == HCRAction.COAST
    assert h.env._next_tick == pytest.approx(100.2)
    for _, remaining, requested_at in h.env.capture.reads:
        assert requested_at + remaining == pytest.approx(expected_deadline)


@pytest.mark.parametrize('overshoot', [0., .000001])
def test_fresh_frame_returned_at_or_after_original_deadline_cannot_commit_reward(make_env, overshoot):
    h = make_env()

    def outcome(after_sequence, timeout):
        h.now[0] += timeout + overshoot
        # Its capture is before lease expiry, but return time has exhausted budget.
        return h.snapshot(after_sequence + 1, h.now[0] - .005)

    h.env.capture.outcome = outcome
    with pytest.raises(LiveTimingError, match='no post-action observation'):
        h.env.step(HCRAction.ACCELERATE)
    assert h.env.reward.advanced == h.tracker.advanced == h.fuel_calls == h.pose_calls == []
    assert len(h.env.transport.applied) == 1 and h.env.transport.releases == 1
    assert h.now[0] == pytest.approx(100.18 + overshoot)


def test_32_ms_terminal_outcome_uses_original_limit_without_calling_estimators(make_env):
    h = make_env()
    h.env.capture.outcome = lambda after_sequence, timeout: h.snapshot(
        after_sequence + 1, h.now[0] - .032, state='terminal')
    observation, reward, terminal, truncated, info = h.env.step(HCRAction.ACCELERATE)
    assert reward == -5. and terminal and not truncated
    assert info['source_sequence_id'] == 2
    assert len(h.env.capture.reads) == 1
    assert len(h.env.reward.advanced) == 1
    assert h.fuel_calls == h.pose_calls == h.tracker.advanced == []
    assert info['reward_terminal'] == -5.
    assert info['max_frame_age_seconds'] == .04
    assert h.env.transport.releases == 1
    assert observation['screen'].shape == (12, 4, 8)


def test_terminal_before_dispatch_does_not_acquire_visual_reserve_or_send_new_action(make_env):
    h = make_env()
    previous = h.snapshot(1, 99.94)
    h.env._decision = previous
    h.env.reward.reset(previous.reading, previous.captured_at)
    h.env._held_action, h.env._held_until = HCRAction.ACCELERATE, 100.14
    h.env._actions.append((99.95, 10., 0.))
    h.env.capture.current = h.snapshot(2, h.now[0] - .032, state='terminal')
    with pytest.raises(TerminalBeforeDispatch) as caught:
        h.env.step(HCRAction.BRAKE_REVERSE)
    assert caught.value.reward == -5.
    assert h.env.transport.applied == []
    assert h.env.capture.reads == []
    assert len(h.env.reward.advanced) == 1
    assert h.fuel_calls == h.pose_calls == h.tracker.advanced == []
    assert h.env.transport.releases == 1
