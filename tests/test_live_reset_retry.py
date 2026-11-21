"""Only recognized ordinary result continuation may be retried during reset."""
from dataclasses import replace

import pytest

from dawn_rl.live_env import LiveEnvironmentError
from test_live_env import clocked_env


def scripted_reset(clocked_env, *, ignored_taps=0, initial="terminal", blink_unknown=False, stale=False):
    env, now, snapshot = clocked_env
    env.controls = replace(env.controls, terminal_restart=(1640, 690), revive_dismiss=(1670, 140))
    state = [initial]
    taps, reads = [], []
    terminal_attempts = [0]
    env.capture.invalidate = lambda: None
    env.capture.reset_metrics = lambda: None

    def latest(*, after_sequence=-1, timeout=0.25):
        now[0] += 0.1
        index = len(reads)
        observed = "unknown" if blink_unknown and index % 2 else state[0]
        reads.append(observed)
        sample = snapshot(index + 1, now[0] - (0.5 if stale else 0.005))
        sample.reading.state = "terminal" if observed == "revive" else observed
        sample.reading.terminal_reason = "revive_prompt" if observed == "revive" else None
        sample.reading.distance_m = 0.0 if observed == "gameplay" else None
        return sample

    def tap(x, y):
        taps.append({"point": (x, y), "time": now[0], "observed": reads[-1]})
        now[0] += 0.005
        if (x, y) == env.controls.terminal_restart:
            terminal_attempts[0] += 1
            if terminal_attempts[0] > ignored_taps:
                state[0] = "menu"
        elif (x, y) == env.controls.start:
            state[0] = "gameplay"

    env.capture.latest = latest
    env.transport.tap = tap
    return env, now, taps, reads


@pytest.mark.parametrize("ignored", [1, 2, 4])
def test_reset_retries_ignored_results_taps_after_cooldown_then_starts_verified_race(clocked_env, ignored):
    env, now, taps, _ = scripted_reset(clocked_env, ignored_taps=ignored)
    started = now[0]
    _, info = env.reset()
    continued = [tap for tap in taps if tap["point"] == env.controls.terminal_restart]
    assert len(continued) == ignored + 1
    assert all(right["time"] - left["time"] >= 1.0
               for left, right in zip(continued, continued[1:]))
    assert all(tap["observed"] == "terminal" for tap in continued)
    assert taps[-1]["point"] == env.controls.start and taps[-1]["observed"] == "menu"
    assert info["distance_m"] == 0 and info["history_valid_frames"] == 4
    assert now[0] - started < env.config.reset_timeout_seconds


@pytest.mark.parametrize("blink_unknown", [False, True])
def test_result_retry_budget_survives_unknown_interludes_and_never_extends_reset_deadline(clocked_env, blink_unknown):
    env, now, taps, reads = scripted_reset(clocked_env, ignored_taps=100, blink_unknown=blink_unknown)
    started = now[0]
    with pytest.raises(LiveEnvironmentError, match="reset did not reach verified"):
        env.reset()
    assert len(taps) == 5
    assert all(tap["point"] == env.controls.terminal_restart and tap["observed"] == "terminal" for tap in taps)
    assert all(right["time"] - left["time"] >= 1.0 for left, right in zip(taps, taps[1:]))
    assert env.config.reset_timeout_seconds <= now[0] - started <= env.config.reset_timeout_seconds + 0.1
    assert ("unknown" in reads) is blink_unknown


@pytest.mark.parametrize("initial,expected_taps", [("unknown", 0), ("revive", 1)])
def test_terminal_retry_policy_does_not_retry_unknown_screens_or_revive_dialogs(clocked_env, initial, expected_taps):
    env, _, taps, _ = scripted_reset(clocked_env, initial=initial)
    with pytest.raises(LiveEnvironmentError, match="reset did not reach verified"):
        env.reset()
    assert len(taps) == expected_taps
    assert all(tap["point"] == env.controls.revive_dismiss for tap in taps)


def test_stale_results_image_never_authorizes_continuation(clocked_env):
    env, _, taps, _ = scripted_reset(clocked_env, stale=True)
    with pytest.raises(LiveEnvironmentError, match="stale"):
        env.reset()
    assert taps == []


def test_failed_results_command_is_not_retried(clocked_env):
    env, _, taps, _ = scripted_reset(clocked_env)

    def fail_tap(x, y):
        taps.append((x, y))
        raise RuntimeError("bound continuation failed")

    env.transport.tap = fail_tap
    with pytest.raises(RuntimeError, match="bound continuation failed"):
        env.reset()
    assert taps == [env.controls.terminal_restart]
