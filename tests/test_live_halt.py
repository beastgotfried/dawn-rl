"""Halting closes a recognized revive modal without starting another race."""
from dataclasses import replace

import pytest

from dawn_rl.hcr import HCRAction
from dawn_rl.live_env import LiveEnvironmentError
from test_live_env import clocked_env


def scripted_halt(clocked_env, states):
    env, now, snapshot = clocked_env
    env.controls = replace(env.controls, revive_dismiss=(1670, 140))
    env.config = replace(env.config, pause_timeout_seconds=0.1)
    env._held_action, env._held_until = HCRAction.ACCELERATE, 101.0
    events, reads = [], []
    original_release = env.transport.release

    def release():
        original_release()
        events.append(("release",))

    def tap(x, y):
        assert env._held_action == HCRAction.COAST
        events.append(("tap", x, y))
        now[0] += 0.001

    def latest(*, after_sequence=-1, timeout=0.25):
        now[0] += 0.01
        index = len(reads)
        state = states[min(index, len(states) - 1)]
        reads.append(state)
        sample = snapshot(index + 1, now[0] - 0.001)
        sample.reading.state = "terminal" if state == "revive" else state
        sample.reading.terminal_reason = "revive_prompt" if state == "revive" else None
        return sample

    env.capture.latest = latest
    env.transport.release, env.transport.tap = release, tap
    return env, events, reads


@pytest.mark.parametrize("stopped", ["terminal", "bonus", "menu", "paused", "promotion"])
def test_halt_dismisses_revive_once_and_requires_a_verified_following_stopped_state(clocked_env, stopped):
    env, events, reads = scripted_halt(clocked_env, ["revive", "revive", stopped])
    env.halt()
    assert reads == ["revive", "revive", stopped]
    assert events == [("release",), ("release",), ("tap", 1670, 140)]
    assert env._halted and env._decision is None and env._held_action == HCRAction.COAST


@pytest.mark.parametrize("states", [["revive"], ["revive", "unknown"]])
def test_repeated_revive_or_unknown_frames_cannot_confirm_dismissal(clocked_env, states):
    env, events, reads = scripted_halt(clocked_env, states)
    env._halted = True  # A prior halt acknowledgement cannot authorize this one.
    with pytest.raises(LiveEnvironmentError, match="could not verify stopped gameplay"):
        env.halt()
    assert not env._halted and len(reads) > 2
    assert [event for event in events if event[0] == "tap"] == [("tap", 1670, 140)]


def test_unknown_screen_is_not_tapped_during_halt(clocked_env):
    env, events, _ = scripted_halt(clocked_env, ["unknown"])
    with pytest.raises(LiveEnvironmentError, match="could not verify stopped gameplay"):
        env.halt()
    assert events == [("release",)] and not env._halted


def test_revive_without_dismissal_calibration_fails_before_any_tap(clocked_env):
    env, events, _ = scripted_halt(clocked_env, ["revive"])
    env.controls = replace(env.controls, revive_dismiss=None)
    with pytest.raises(LiveEnvironmentError, match="revive dismissal.*calibrated"):
        env.halt()
    assert events == [("release",)] and not env._halted


def test_failed_dismissal_command_prevents_halt_confirmation(clocked_env):
    env, events, reads = scripted_halt(clocked_env, ["revive", "terminal"])

    def fail_tap(x, y):
        events.append(("tap", x, y))
        raise RuntimeError("dismissal command failed")

    env.transport.tap = fail_tap
    with pytest.raises(RuntimeError, match="dismissal command failed"):
        env.halt()
    assert not env._halted and reads == ["revive"]
    assert events == [("release",), ("release",), ("tap", 1670, 140)]


def test_normal_terminal_still_halts_without_menu_input(clocked_env):
    env, events, reads = scripted_halt(clocked_env, ["terminal"])
    env.halt()
    assert env._halted and reads == ["terminal"] and events == [("release",)]
