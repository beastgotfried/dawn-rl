"""Halting closes a recognized revive modal without starting another race."""
from dataclasses import replace
import json

import pytest

from dawn_rl.hcr import HCRAction
from dawn_rl.live_env import LiveEnvironmentError, sanitize_environment_diagnostics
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
    diagnostics = env.diagnostics()
    assert diagnostics["halt_stage"] == diagnostics["halt_menu_action"] == "revive_dismiss"
    assert diagnostics["halt_entry"]["terminal_reason"] == "revive_prompt"
    assert diagnostics["halt_menu_frame"]["sequence_id"] == diagnostics["current"]["sequence_id"]


def test_normal_terminal_still_halts_without_menu_input(clocked_env):
    env, events, reads = scripted_halt(clocked_env, ["terminal"])
    env.halt()
    assert env._halted and reads == ["terminal"] and events == [("release",)]


def test_unknown_result_after_revive_retains_entry_action_and_bounded_trace(clocked_env):
    env, events, _ = scripted_halt(clocked_env, ["revive", "unknown"])
    prior_sequence = env._decision.sequence_id
    trace = [{"state": "unknown", "sequence_id": index, "authorization": "private-session-token"}
             for index in range(64)]
    env.capture.recent_metadata = lambda: trace
    with pytest.raises(LiveEnvironmentError, match="could not verify stopped gameplay"):
        env.halt()
    diagnostics = env.diagnostics()
    assert diagnostics["failure_latched"] and diagnostics["failure_kind"] == "halt"
    assert diagnostics["halt_stage"] == "timeout"
    assert diagnostics["previous"]["sequence_id"] == prior_sequence
    assert diagnostics["halt_entry"]["state"] == "terminal"
    assert diagnostics["halt_entry"]["terminal_reason"] == "revive_prompt"
    assert diagnostics["halt_menu_action"] == "revive_dismiss"
    assert diagnostics["halt_menu_frame"]["sequence_id"] == diagnostics["halt_entry"]["sequence_id"]
    assert diagnostics["current"]["state"] == "unknown"
    assert diagnostics["current"]["sequence_id"] > diagnostics["halt_entry"]["sequence_id"]
    assert diagnostics["failed_at"] > diagnostics["halt_started_at"]
    assert [row["sequence_id"] for row in diagnostics["recent_frames"]] == list(range(32, 64))
    assert "private-session-token" not in json.dumps(diagnostics, allow_nan=False)
    assert env._held_action == HCRAction.COAST and not env._halted
    assert [event for event in events if event[0] == "tap"] == [("tap", 1670, 140)]
    trace.clear()  # Subsequent capture cleanup cannot erase the failure record.
    diagnostics["halt_entry"]["state"] = "gameplay"
    assert len(env.diagnostics()["recent_frames"]) == 32
    assert env.diagnostics()["halt_entry"]["state"] == "terminal"


def test_missing_first_halt_frame_keeps_preceding_decision_and_release(clocked_env):
    env, events, _ = scripted_halt(clocked_env, ["terminal"])
    prior_sequence = env._decision.sequence_id

    def no_frame(**kwargs):
        raise LiveEnvironmentError("frame source failed")

    env.capture.latest = no_frame
    with pytest.raises(LiveEnvironmentError, match="frame source failed"):
        env.halt()
    diagnostics = env.diagnostics()
    assert diagnostics["halt_stage"] == "initial_frame"
    assert diagnostics["halt_entry"] is diagnostics["current"] is None
    assert diagnostics["previous"]["sequence_id"] == prior_sequence
    assert diagnostics["halt_menu_action"] is None
    assert events == [("release",)] and env._decision is None


def test_halt_failure_does_not_overwrite_a_latched_driving_failure(clocked_env):
    env, _, _ = scripted_halt(clocked_env, ["unknown"])
    original = {"failure_latched": True, "failure_kind": "timing", "failed_at": 99.0}
    env._failure_diagnostics = original
    with pytest.raises(LiveEnvironmentError, match="could not verify stopped gameplay"):
        env.halt()
    assert env._failure_diagnostics is original
    assert env.diagnostics()["failure_kind"] == "timing"
    assert "halt_stage" not in env.diagnostics()


def test_failed_halt_trace_collection_does_not_mask_original_error(clocked_env):
    env, _, _ = scripted_halt(clocked_env, ["unknown"])

    def fail_trace():
        raise RuntimeError("private-session-token")

    env.capture.recent_metadata = fail_trace
    with pytest.raises(LiveEnvironmentError, match="could not verify stopped gameplay"):
        env.halt()
    diagnostics = env.diagnostics()
    assert diagnostics["diagnostics_unavailable"]
    assert diagnostics["halt_entry"]["state"] == diagnostics["current"]["state"] == "unknown"
    assert diagnostics["halt_menu_action"] is None
    assert "private-session-token" not in json.dumps(diagnostics)


def test_halt_metadata_sanitizer_rejects_arbitrary_stages_actions_and_frame_fields():
    raw = {
        "failure_kind": "halt", "halt_stage": "private-session-token",
        "halt_menu_action": "private-session-token", "halt_started_at": float("nan"),
        "halt_entry": {"state": "private-session-token", "pixels": "private-session-token"},
        "halt_menu_frame": {"state": "gameplay", "terminal_reason": "private-session-token"},
        "exception": "private-session-token",
    }
    diagnostics = sanitize_environment_diagnostics(raw)
    assert diagnostics["failure_kind"] == "halt"
    assert diagnostics["halt_stage"] == diagnostics["halt_menu_action"] == "unknown"
    assert diagnostics["halt_started_at"] is None
    assert diagnostics["halt_entry"]["state"] == "unknown"
    assert diagnostics["halt_menu_frame"]["terminal_reason"] == "other"
    assert "private-session-token" not in json.dumps(diagnostics, allow_nan=False)
