"""A missing history slot may recover; invalid provenance never does."""
from dataclasses import replace

import numpy as np
import pytest

from dawn_rl.hcr import HCRAction
from dawn_rl.hud_observations import FreshHeadHudObservationBuilder
from dawn_rl.live_env import LiveEnvironmentError, LiveTimingError, GameplayGap
from dawn_rl.race_vision import ProgressReward
from dawn_rl.realtime import TimingConfig
from scripts.drive_trophy_truck import resume_after_gap
from test_live_env import CALIBRATION, clocked_env  # Shared deterministic clock fixture.


@pytest.mark.parametrize('outcome', ['timeout', 'unknown', 'terminal'])
def test_peek_cannot_reuse_stale_or_invalidated_gameplay(clocked_env, outcome):
    env, now, snapshot = clocked_env
    env.timing = TimingConfig(capture_hz=60, history_hz=30, control_hz=10,
                              max_frame_age_seconds=.04, max_action_age_seconds=.2)
    env._next_tick = 100.1
    calls = []

    def latest(*, after_sequence=-1, timeout=.25):
        if after_sequence < 0:
            return env.capture.sample
        calls.append((after_sequence, now[0] + timeout))
        if len(calls) == 1:
            return snapshot(2, 100.064)
        if len(calls) == 2:
            if outcome == 'timeout':
                now[0] += timeout
                raise LiveTimingError('continuous frame stream timed out')
            now[0] += .002
            frame = replace(snapshot(3, 100.092), valid_frames=0, generation=2,
                            invalidations=int(outcome == 'unknown'))
            frame.reading.state = outcome
            frame.reading.distance_m = None
            return frame
        now[0] = 100.115
        return snapshot(4, 100.089)

    env.capture.latest = latest
    if outcome == 'unknown':
        with pytest.raises(LiveEnvironmentError, match='invalid screen'):
            env.step(HCRAction.ACCELERATE)
        assert env.transport.releases == 1
    else:
        _, _, terminal, _, info = env.step(HCRAction.ACCELERATE)
        assert terminal == (outcome == 'terminal')
        assert info['source_sequence_id'] == (3 if terminal else 4)
        assert info['action_lease_expires_at'] == pytest.approx(100.18)
    assert len(env.transport.applied) == 1
    assert all(deadline <= 100.18 for _, deadline in calls)


@pytest.mark.parametrize('state, generations, expected', [
    ('gameplay', 1, True), ('gameplay', 2, False), ('unknown', 1, False), ('terminal', 1, False),
])
def test_only_an_isolated_source_gap_is_distinct_from_an_invalid_screen(
        clocked_env, state, generations, expected):
    env, now, snapshot = clocked_env
    previous = env._decision
    env.timing = TimingConfig(capture_hz=60, history_hz=30, control_hz=10,
                              max_frame_age_seconds=.04, max_action_age_seconds=.2)
    env._next_tick = 100.1

    def latest(*, after_sequence=-1, timeout=.25):
        if after_sequence < 0:
            return previous
        sample = replace(snapshot(4, now[0] - .005), invalidations=1,
                         generation=previous.generation + generations, valid_frames=1)
        sample.reading.state = state
        return sample

    env.capture.latest = latest
    with pytest.raises(LiveEnvironmentError) as error:
        env.step(HCRAction.ACCELERATE)
    assert isinstance(error.value, GameplayGap) is expected
    assert env.transport.releases == 1 and env._decision is None


def test_frozen_driver_releases_before_unready_history_exhausts_lease(clocked_env):
    env, now, snapshot = clocked_env
    env.timing = TimingConfig(capture_hz=60, history_hz=30, control_hz=10,
                              max_frame_age_seconds=.04, max_action_age_seconds=.2)
    env._next_tick = 100.1
    previous = env._decision
    calls = []

    def latest(*, after_sequence=-1, timeout=.25):
        if after_sequence < 0:
            return previous
        calls.append(after_sequence)
        now[0] = 100.131
        return replace(snapshot(7, 100.115), valid_frames=1)

    env.capture.latest = latest
    with pytest.raises(GameplayGap) as failure:
        env.step(HCRAction.ACCELERATE, release_on_history_loss=True)
    assert calls == [previous.sequence_id]
    assert failure.value.sample.sequence_id == 7
    assert now[0] < previous.captured_at + .2
    assert env._decision is None and env.transport.releases == 1
    assert env.reward.previous == 1


@pytest.mark.parametrize("receipt", ["accepted", "rejected", "expired", "late", "missing"])
def test_gap_recovery_uses_only_the_step_release(clocked_env, monkeypatch, receipt):
    import dawn_rl.live_env as live_env
    import scripts.drive_trophy_truck as driver

    env, now, snapshot = clocked_env
    monkeypatch.setattr(driver, 'time', live_env.time)
    env.timing = TimingConfig(capture_hz=60, history_hz=30, control_hz=10,
                              max_frame_age_seconds=.04, max_action_age_seconds=.2)
    env._next_tick = 100.1
    env.visual_reward = None
    previous = env._decision
    env.reward = ProgressReward()
    env.reward.reset(previous.reading, previous.captured_at)
    gap_sample = replace(snapshot(7, 100.095), valid_frames=1)
    fresh = replace(snapshot(14, 100.22), frame_timestamps=(100.12, 100.15, 100.18, 100.22),
                    frame_sequence_ids=(8, 10, 12, 14))

    def latest(*, after_sequence=-1, timeout=.25):
        if after_sequence < 0:
            return previous
        if after_sequence == previous.sequence_id:
            return gap_sample
        assert after_sequence == gap_sample.sequence_id and receipt == 'accepted'
        now[0] = 100.23
        return fresh

    def release():
        env.transport.releases += 1
        now[0] = 100.19 if receipt == 'late' else 100.102
        if receipt != 'missing':
            return dict(accepted=receipt != 'rejected', applied_action=0, accepted_at=now[0],
                        lease_expirations=int(receipt == 'expired'))

    env.capture.latest = latest
    env.transport.release = release
    with pytest.raises(GameplayGap) as failure:
        env.step(HCRAction.ACCELERATE, release_on_history_loss=True)
    if receipt == 'accepted':
        _, info, released = resume_after_gap(env, failure.value)
        assert info['source_sequence_id'] == fresh.sequence_id and released == 100.102
        assert env._decision is fresh and env.reward.distance_m == fresh.reading.distance_m
    else:
        with pytest.raises(ValueError, match='release'):
            resume_after_gap(env, failure.value)
        assert env._decision is None and env.reward.distance_m == previous.reading.distance_m
    assert env.transport.releases == 1


def test_real_frame_hole_recovers_inside_original_lease(clocked_env):
    env, now, snapshot = clocked_env
    builder = FreshHeadHudObservationBuilder(CALIBRATION, history_hz=30)
    pixels = np.zeros((16, 32, 3), dtype=np.uint8)
    prepared = {}
    for index in range(13):
        if index in {8, 9, 10}:
            continue
        captured = 99.98 + (index - 7) / 60
        images = (builder.reset if index == 0 else builder.append)(
            pixels, timestamp_seconds=captured, sequence_id=index)
        prepared[index] = replace(snapshot(index, captured), images=images,
                                  valid_frames=builder.valid_frames,
                                  frame_timestamps=builder.timestamps,
                                  frame_sequence_ids=builder.sequence_ids)
    assert prepared[7].valid_frames == 4
    assert prepared[11].valid_frames < 4
    assert prepared[12].valid_frames == 4
    env._decision = env.capture.sample = prepared[7]
    env.reward.reset(prepared[7].reading, prepared[7].captured_at)
    reads = []

    def latest(*, after_sequence=-1, timeout=.25):
        if after_sequence < 0:
            return prepared[7]
        reads.append((after_sequence, timeout))
        sample = prepared[11 if after_sequence == 7 else 12]
        now[0] = max(now[0], sample.published_at)
        return sample

    env.capture.latest = latest
    _, reward, terminal, truncated, info = env.step(HCRAction.ACCELERATE)
    assert not terminal and not truncated
    assert reward == 5  # One advance from7 directly to12, no padded outcome.
    assert info['source_sequence_id'] == 12
    assert info['history_valid_frames'] == 4
    assert len(set(info['history_frame_sequence_ids'])) == 4
    assert info['action_source_sequence_id'] == 7
    assert info['action_lease_expires_at'] == pytest.approx(100.08)
    assert env._next_tick == pytest.approx(100.1)
    assert now[0] < info['action_lease_expires_at']
    assert len(env.transport.applied) == 1 and env.transport.releases == 0
    assert [seq for seq, _ in reads] == [7, 11]
    assert reads[1][1] <= reads[0][1]


@pytest.mark.parametrize('action', [HCRAction.ACCELERATE, HCRAction.COAST])
def test_unready_history_cannot_extend_control_or_lease_deadline(clocked_env, action):
    env, now, snapshot = clocked_env
    env.timing = TimingConfig(capture_hz=60, history_hz=30, control_hz=10,
                              max_frame_age_seconds=.04, max_action_age_seconds=.2)
    env._next_tick = 100.1
    calls = []

    def latest(*, after_sequence=-1, timeout=.25):
        if after_sequence < 0:
            return env.capture.sample
        calls.append((now[0], timeout))
        now[0] += min(.016, timeout)
        return replace(snapshot(after_sequence + 1, now[0] - .002), valid_frames=2)

    env.capture.latest = latest
    with pytest.raises(LiveTimingError, match='no post-action observation'):
        env.step(action)
    expected_deadline = 100.18 if action == HCRAction.ACCELERATE else 100.2
    assert now[0] == pytest.approx(expected_deadline)
    assert all(start + timeout == pytest.approx(expected_deadline) for start, timeout in calls)
    assert len(env.transport.applied) == 1 and env.transport.releases == 1
    assert env.reward.previous == 1  # Rejected history never becomes a reward.


@pytest.mark.parametrize('change', ['invalidations', 'generation', 'unknown'])
def test_history_wait_does_not_mask_discontinuity(clocked_env, change):
    env, now, snapshot = clocked_env
    calls = []

    def latest(*, after_sequence=-1, timeout=.25):
        if after_sequence < 0:
            return env.capture.sample
        calls.append(after_sequence)
        sample = replace(snapshot(2, now[0] - .005), valid_frames=1)
        if change == 'unknown':
            sample.reading.state = 'unknown'
        else:
            sample = replace(sample, **{change: getattr(sample, change) + 1})
        return sample

    env.capture.latest = latest
    with pytest.raises(LiveEnvironmentError, match='invalid screen'):
        env.step(HCRAction.ACCELERATE)
    assert len(calls) == 1
    assert env.transport.releases == 1
    assert env.reward.previous == 1


def test_true_terminal_is_accepted_without_history_warmup(clocked_env):
    env, now, snapshot = clocked_env

    def latest(*, after_sequence=-1, timeout=.25):
        if after_sequence < 0:
            return env.capture.sample
        sample = replace(snapshot(2, now[0] - .005), valid_frames=0, generation=2)
        sample.reading.state = 'terminal'
        sample.reading.distance_m = None
        return sample

    env.capture.latest = latest
    _, reward, terminal, truncated, info = env.step(HCRAction.ACCELERATE)
    assert terminal and not truncated and reward == -1
    assert info['history_valid_frames'] == 0
    assert env.transport.releases == 1
