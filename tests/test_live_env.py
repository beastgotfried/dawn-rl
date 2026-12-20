"""Synthetic transport tests; no device is contacted or gameplay claimed."""
from types import SimpleNamespace
from collections import deque
from dataclasses import replace
import json
import math
import threading
import time

import numpy as np
import pytest

from dawn_rl.hcr import HCRAction
from dawn_rl.hud_observations import HudCalibration
from dawn_rl.live_env import (LiveRaceEnv, RaceCapture, RaceSnapshot, RaceControls,
                              LiveEnvConfig, LiveEnvironmentError, TerminalBeforeDispatch,
                              _SourceCadence, _wait_until)
from dawn_rl.realtime import TimingConfig


CALIBRATION = HudCalibration(screen_width=32, screen_height=16,
                             fuel_roi=(0, 0, 10, 4), rpm_roi=(16, 8, 32, 16))


def test_control_wait_bounds_timer_coalescing_without_busy_spin(monkeypatch):
    import dawn_rl.live_env as module
    now = [100.0]
    sleeps = []

    def coalesced_sleep(delay):
        assert delay > 0
        sleeps.append(delay)
        # Observed host behavior: long timers can slip several milliseconds;
        # short timer requests have much smaller coalescing allowance.
        now[0] += delay + (0.008 if delay > .001 else .0002)

    monkeypatch.setattr(module, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=coalesced_sleep))
    _wait_until(100.05)
    assert 100.05 <= now[0] < 100.051
    assert 1 < len(sleeps) < 20


def test_control_wait_does_not_hide_a_host_stall_or_extend_deadline(monkeypatch):
    import dawn_rl.live_env as module
    now = [100.0]
    sleeps = []

    def stalled_sleep(delay):
        sleeps.append(delay)
        now[0] += delay + .1

    monkeypatch.setattr(module, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=stalled_sleep))
    _wait_until(100.05)
    assert now[0] > 100.1
    assert len(sleeps) == 1
    _wait_until(100.05)  # Already late: return for the caller's lease checks.
    assert len(sleeps) == 1


class Transport:
    def __init__(self, state="menu"):
        self.state, self.sequence, self.distance = state, 0, 0
        self.action = HCRAction.COAST
        self.events = []
        self.reject = False
        self.stale = False
        self.failed = False
        self.closed = False
        self.freeze_sequence = False
        self.crash = False
        self.next_frame_at = time.monotonic()

    def read_latest(self, timeout_seconds):
        if self.failed:
            raise ConnectionError("test stream failure")
        if self.closed:
            return None
        # Model a continuous 60 Hz source independently of reader call rate.
        # The old instantaneous fake fabricated frames on every read.
        now = time.monotonic()
        delay = max(0.0, self.next_frame_at - now)
        if delay > timeout_seconds:
            time.sleep(timeout_seconds)
            return None
        time.sleep(delay)
        now = time.monotonic()
        captured_at = self.next_frame_at + max(0, math.floor((now - self.next_frame_at) * 60)) / 60
        self.next_frame_at = captured_at + 1 / 60
        if not self.freeze_sequence:
            self.sequence += 1
        if self.action == HCRAction.ACCELERATE and self.state == "gameplay":
            self.distance += 1
        if self.crash and self.action != HCRAction.COAST:
            self.state = "terminal"
        pixels = np.zeros((16, 32, 3), np.uint8)
        pixels[..., 0] = self._state_code()
        pixels[..., 1] = self.distance
        now = time.monotonic()
        return SimpleNamespace(pixels=pixels, captured_at=captured_at - (0.5 if self.stale else 0.001),
                               received_at=now, sequence_id=self.sequence)

    def _state_code(self):
        return {"menu": 1, "gameplay": 2, "paused": 3, "terminal": 4, "unknown": 5}[self.state]

    def apply(self, action, *, expires_at, source_sequence_id):
        self.events.append(("apply", action, source_sequence_id))
        self.action = action
        return {"accepted": not self.reject, "applied_action": int(action), "accepted_at": time.monotonic()}

    def release(self):
        self.events.append(("release",))
        self.action = HCRAction.COAST

    def tap(self, x, y):
        self.events.append(("tap", x, y))
        if (x, y) == (1798, 730) and self.state == "menu":
            self.state, self.distance = "gameplay", 0
        elif (x, y) == (2234, 80) and self.state == "gameplay":
            self.state = "paused"
        elif (x, y) == (1260, 470) and self.state == "paused":
            self.state, self.distance = "gameplay", 0

    def close(self):
        self.closed = True
        self.release()


class Vision:
    def analyze(self, pixels):
        state = {1: "menu", 2: "gameplay", 3: "paused", 4: "terminal", 5: "unknown"}[int(pixels[0, 0, 0])]
        return SimpleNamespace(state=state, distance_m=float(pixels[0, 0, 1]) if state == "gameplay" else None,
                               confidence=1.0, state_confidence=1.0,
                               terminal_reason="crash" if state == "terminal" else None)


class Reward:
    def reset(self, reading, timestamp):
        self.previous = reading.distance_m

    def advance(self, reading, timestamp):
        if reading.state == "terminal":
            return -1.0
        delta = reading.distance_m - self.previous
        self.previous = reading.distance_m
        return delta


@pytest.mark.parametrize("halt_first", [False, True])
def test_reset_declines_revive_then_dismisses_bonus_before_new_race(halt_first):
    class LifecycleTransport(Transport):
        def _state_code(self):
            if self.state in {"revive", "bonus"}:
                return {"revive": 4, "bonus": 1}[self.state]
            return super()._state_code()

        def read_latest(self, timeout_seconds):
            frame = super().read_latest(timeout_seconds)
            if frame is not None:
                frame.pixels[..., 2] = {"revive": 10, "bonus": 20}.get(self.state, 0)
            return frame

        def tap(self, x, y):
            if self.state == "revive" and (x, y) == (1670, 140):
                self.events.append(("tap", x, y))
                self.state = "terminal"
            elif self.state == "terminal" and (x, y) == (1640, 690):
                self.events.append(("tap", x, y))
                self.state = "bonus"
            elif self.state == "bonus" and (x, y) == (1578, 160):
                self.events.append(("tap", x, y))
                self.state = "menu"
            else:
                super().tap(x, y)

    class LifecycleVision(Vision):
        def analyze(self, pixels):
            result = super().analyze(pixels)
            if pixels[0, 0, 2] == 10:
                result.terminal_reason = "revive_prompt"
            elif pixels[0, 0, 2] == 20:
                result.state = "bonus"
                result.distance_m = None
            return result

    transport = LifecycleTransport("revive")
    env = LiveRaceEnv(transport, LifecycleVision(), Reward(), CALIBRATION,
                      controls=RaceControls(terminal_restart=(1640, 690), bonus_dismiss=(1578, 160),
                                            revive_dismiss=(1670, 140)))
    try:
        if halt_first:
            env.halt()
            assert transport.state == "terminal" and env._halted
            assert [event for event in transport.events if event[0] == "tap"] == [("tap", 1670, 140)]
        _, info = env.reset()
        assert info["distance_m"] == 0 and info["history_valid_frames"] == 4
        assert [event for event in transport.events if event[0] == "tap"] == [
            ("tap", 1670, 140), ("tap", 1640, 690), ("tap", 1578, 160), ("tap", 1798, 730)]
    finally:
        env.close()


@pytest.fixture
def live():
    transport = Transport()
    env = LiveRaceEnv(transport, Vision(), Reward(), CALIBRATION)
    try:
        yield env, transport
    finally:
        env.close()


def test_reset_refuses_promotion_without_verified_regular_start():
    class PromotionVision(Vision):
        def analyze(self, pixels):
            result = super().analyze(pixels)
            result.state = "promotion"
            return result

    controls = RaceControls(start_regular=None)
    transport = Transport()
    env = LiveRaceEnv(transport, PromotionVision(), Reward(), CALIBRATION, controls=controls)
    try:
        with pytest.raises(LiveEnvironmentError, match="promotion reset position"):
            env.reset()
        assert not any(event[0] == "tap" for event in transport.events)
    finally:
        env.close()


def test_reset_enters_race_from_menu_and_waits_for_four_real_frames(live):
    env, transport = live
    obs, info = env.reset()
    assert info["game_state"] == "gameplay"
    assert info["history_valid_frames"] == 4
    assert info["distance_m"] == 0
    assert obs["screen"].shape == (12, 72, 160)
    assert transport.events.count(("tap", 1798, 730)) == 1
    assert not any(event[0] == "apply" for event in transport.events)


def test_continuous_capture_and_held_action_transition(live):
    env, transport = live
    _, first = env.reset()
    for _ in range(3):
        obs, reward, terminated, truncated, info = env.step(HCRAction.ACCELERATE)
        assert reward > 0 and not terminated and not truncated
        assert info["action_accepted"]
        assert info["executed_action"] == int(HCRAction.ACCELERATE)
        assert info["source_sequence_id"] > info["action_source_sequence_id"]
        assert info["effective_input_at"] is None
        assert obs["screen"].dtype == np.uint8
    assert len([event for event in transport.events if event[0] == "apply"]) == 3
    assert len([event for event in transport.events if event[0] == "tap"]) == 1
    env.halt()
    assert transport.state == "paused" and transport.action == HCRAction.COAST
    # Metrics start at the episode boundary, excluding menu/history warmup.
    assert env.metrics()["observations_processed"] >= 3


def test_opt_in_perception_trace_retains_full_collection_after_clean_halt():
    transport = Transport()
    env = LiveRaceEnv(transport, Vision(), Reward(), CALIBRATION,
                      timing=TimingConfig(capture_hz=60, history_hz=30, control_hz=10,
                                          max_frame_age_seconds=.06, max_action_age_seconds=.2),
                      config=LiveEnvConfig(diagnostic_trace=True))
    try:
        env.reset()
        for _ in range(8):
            env.step(HCRAction.COAST)
        env.halt()
        assert transport.state == "paused" and transport.action == HCRAction.COAST
        trace = env.capture.diagnostic_trace_snapshot()
        assert trace['available'] and trace['total_recorded'] > 32
        assert trace['overwritten'] == 0
        assert len(trace['entries']) == trace['total_recorded']
        assert len(env.capture.recent_metadata()) == 32
        sequences = [row['sequence_id'] for row in trace['entries']]
        assert sequences == sorted(set(sequences))
        assert all('diagnostic_pixels' not in row and 'images' not in row for row in trace['entries'])
        json.dumps(trace, allow_nan=False)
        env.capture.reset_metrics()
        assert env.capture.diagnostic_trace_snapshot()['entries'][:len(sequences)] == trace['entries']
        assert len(env.selection_trace_snapshot()['entries']) == 8
    finally:
        env.close()


def test_rejected_sampled_action_aborts_and_releases(live):
    env, transport = live
    env.reset()
    transport.reject = True
    with pytest.raises(LiveEnvironmentError, match="acknowledged"):
        env.step(HCRAction.ACCELERATE)
    assert transport.action == HCRAction.COAST


def test_policy_delay_does_not_turn_into_catchup_burst(live):
    env, transport = live
    env.reset()
    time.sleep(0.06)
    with pytest.raises(LiveEnvironmentError, match="slot"):
        env.step(HCRAction.ACCELERATE)
    assert not any(event[0] == "apply" for event in transport.events)


def test_terminal_is_reported_with_zero_progress_reward_and_no_bootstrap_image(live):
    env, transport = live
    before, _ = env.reset()
    transport.crash = True
    obs, reward, terminal, truncated, info = env.step(HCRAction.ACCELERATE)
    assert terminal and not truncated and reward == -1
    assert info["terminal_reason"] == "crash"
    assert np.array_equal(obs["screen"], before["screen"])
    env.halt()
    assert transport.action == HCRAction.COAST


def test_reset_restarts_paused_race(live):
    env, transport = live
    env.reset()
    env.step(HCRAction.ACCELERATE)
    env.halt()
    _, info = env.reset()
    assert info["episode_id"] == 2
    assert info["distance_m"] == 0
    assert ("tap", 1260, 470) in transport.events


def test_reset_restarts_existing_gameplay_even_at_zero_metres():
    transport = Transport("gameplay")
    env = LiveRaceEnv(transport, Vision(), Reward(), CALIBRATION)
    try:
        _, info = env.reset()
        assert info["distance_m"] == 0
        taps = [event for event in transport.events if event[0] == "tap"]
        assert taps == [("tap", 2234, 80), ("tap", 1260, 470)]
        assert info["history_valid_frames"] == 4
    finally:
        env.close()


@pytest.fixture
def clocked_env(monkeypatch):
    """Step-clock seam without threads, sleeps or actual device interaction."""
    import dawn_rl.live_env as module
    now = [100.0]

    def sleep(delay):
        now[0] += delay

    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    images = {"screen": np.zeros((12, 72, 160), np.uint8),
              "fuel": np.zeros((3, 16, 96), np.uint8), "rpm": np.zeros((3, 48, 64), np.uint8)}

    def snapshot(seq, captured):
        reading = SimpleNamespace(state="gameplay", distance_m=float(seq), terminal_reason=None,
                                  confidence=1.0, state_confidence=1.0)
        return RaceSnapshot(images, reading, captured, captured + 0.001, seq, 1, 4, captured + 0.002)

    class Capture:
        def __init__(self):
            self.sample = snapshot(1, 99.98)

        def latest(self, *, after_sequence=-1, timeout=0.25):
            if after_sequence >= 0:
                self.sample = snapshot(after_sequence + 1, now[0] - 0.005)
            return self.sample

    class Pedals:
        def __init__(self):
            self.applied = []
            self.releases = 0
            self.expirations = 0
            self.bad_action = None
            self.ack_delay = 0.001

        def apply(self, action, **kwargs):
            self.applied.append((action, kwargs))
            now[0] += self.ack_delay
            return {"accepted": True, "applied_action": int(action) if self.bad_action is None else self.bad_action,
                    "accepted_at": now[0], "lease_expirations": self.expirations}

        def release(self):
            self.releases += 1

    env = LiveRaceEnv.__new__(LiveRaceEnv)
    env.transport, env.capture = Pedals(), Capture()
    env._transport_factory, env._stream_epoch, env._failure_diagnostics = None, 0, None
    env.reward, env.controls, env.config, env.timing = Reward(), RaceControls(), LiveEnvConfig(), TimingConfig()
    env._decision = env.capture.sample
    env.reward.reset(env._decision.reading, env._decision.captured_at)
    env._episode, env._episode_started, env._next_tick = 1, 100.0, 100.05
    env._halted = env._closed = env._closing = False
    env._close_release_attempted = env._close_release_failed = False
    env._diagnostic_export_ready = False
    env._stream_retired = False
    env._clock_renewal_pending = False
    env._held_action, env._held_until, env._lease_expirations = HCRAction.COAST, 0.0, None
    env._actions = deque()
    return env, now, snapshot


def test_boolean_action_receipt_cannot_impersonate_accelerator(clocked_env):
    env, _, _ = clocked_env
    env.transport.bad_action = True
    with pytest.raises(LiveEnvironmentError, match="acknowledged"):
        env.step(HCRAction.ACCELERATE)
    assert env.transport.releases == 1


def test_held_lease_must_cover_current_control_boundary(clocked_env):
    env, _, snapshot = clocked_env
    env._decision = env.capture.sample = snapshot(1, 99.94)
    with pytest.raises(LiveEnvironmentError, match="cannot cover"):
        env.step(HCRAction.ACCELERATE)
    assert not env.transport.applied
    assert env.transport.releases == 1


def test_coast_does_not_require_a_physical_contact_lease(clocked_env):
    env, _, snapshot = clocked_env
    env._decision = env.capture.sample = snapshot(1, 99.94)
    _, _, _, _, info = env.step(HCRAction.COAST)
    assert info["action_accepted"]
    assert env._held_action == HCRAction.COAST


def test_expiry_between_decisions_aborts_even_before_next_action_slot(clocked_env):
    env, now, _ = clocked_env
    env.step(HCRAction.ACCELERATE)
    now[0] = 100.09  # Previous lease ended100.08; next tick is100.10.
    with pytest.raises(LiveEnvironmentError, match="expired between"):
        env.step(HCRAction.ACCELERATE)
    assert len(env.transport.applied) == 1
    assert env.transport.releases == 1


def test_expiry_during_replacement_acknowledgement_aborts(clocked_env):
    env, _, _ = clocked_env
    env.step(HCRAction.ACCELERATE)
    env.transport.ack_delay = 0.04
    with pytest.raises(LiveEnvironmentError, match="replacement acknowledgement"):
        env.step(HCRAction.BRAKE_REVERSE)
    assert env.transport.releases == 1


def test_bridge_expiry_counter_invalidates_the_pending_rollout(clocked_env):
    env, _, _ = clocked_env
    env.step(HCRAction.ACCELERATE)
    env.transport.expirations = 1
    with pytest.raises(LiveEnvironmentError, match="bridge reports"):
        env.step(HCRAction.ACCELERATE)
    assert env.transport.releases == 1


def test_healthy_hold_renewal_keeps_receipts_and_lease_boundaries(clocked_env):
    env, _, _ = clocked_env
    env.step(HCRAction.ACCELERATE)
    _, _, _, _, info = env.step(HCRAction.ACCELERATE)
    assert info["lease_expirations"] == 0
    assert info["action_lease_expires_at"] == pytest.approx(100.145)
    assert env.transport.releases == 0


def test_step_failure_latches_offending_frame_before_release_mutates_capture(clocked_env):
    env, now, snapshot = clocked_env
    previous = env._decision
    trace = []
    original_latest, original_release = env.capture.latest, env.transport.release

    def latest(*, after_sequence=-1, timeout=0.25):
        if after_sequence < 0:
            return original_latest(after_sequence=after_sequence, timeout=timeout)
        sample = replace(snapshot(2, now[0] - 0.005), valid_frames=3, invalidations=1)
        env.capture.sample = sample
        trace.append({"state": "gameplay", "sequence_id": 2, "captured_at": sample.captured_at,
                      "generation": 1, "invalidations": 1, "valid_frames": 3})
        return sample

    def release():
        original_release()
        env.capture.sample.reading.state = "paused"
        env.capture.sample.reading.distance_m = None
        trace.clear()

    env.capture.latest = latest
    env.capture.recent_metadata = lambda: trace
    env.transport.release = release
    env._last_outcome_capture = 99.9
    with pytest.raises(LiveEnvironmentError, match="invalid screen or source gap"):
        env.step(HCRAction.ACCELERATE)
    diagnostics = env.diagnostics()
    assert diagnostics["failure_latched"] and diagnostics["failure_kind"] == "environment"
    assert diagnostics["previous"]["captured_at"] == previous.captured_at
    assert diagnostics["current"]["state"] == "gameplay"
    assert diagnostics["current"]["distance_m"] == 2
    assert diagnostics["current"]["valid_frames"] == 3
    assert diagnostics["current"]["invalidations"] == 1
    assert diagnostics["recent_frames"][-1]["captured_at"] > env._last_outcome_capture
    assert diagnostics["held_action"] == int(HCRAction.ACCELERATE)
    assert env._held_action == HCRAction.COAST and env.transport.releases == 1
    diagnostics["current"]["state"] = "private-session-token"
    diagnostics["recent_frames"].clear()
    assert env.diagnostics()["current"]["state"] == "gameplay"
    assert len(env.diagnostics()["recent_frames"]) == 1
    assert "images" not in json.dumps(env.diagnostics())


def test_diagnostic_trace_failure_keeps_snapshots_and_never_masks_control_error(clocked_env):
    env, _, _ = clocked_env

    def fail_trace():
        raise RuntimeError("private-session-token")

    env.capture.recent_metadata = fail_trace
    env.transport.bad_action = True
    with pytest.raises(LiveEnvironmentError, match="acknowledged"):
        env.step(HCRAction.ACCELERATE)
    diagnostics = env.diagnostics()
    assert diagnostics["diagnostics_unavailable"]
    assert diagnostics["previous"]["valid_frames"] == diagnostics["current"]["valid_frames"] == 4
    assert env.transport.releases == 1
    assert "private-session-token" not in json.dumps(diagnostics)


def test_ten_hz_decisions_hold_for_a_hundred_ms_with_explicit_source_bound(clocked_env):
    env, now, _ = clocked_env
    env.timing = TimingConfig(capture_hz=60, history_hz=30, control_hz=10,
                              max_frame_age_seconds=.04, max_action_age_seconds=.2)
    env._next_tick = 100.1
    _, _, _, _, first = env.step(HCRAction.ACCELERATE)
    assert now[0] == pytest.approx(100.1)
    assert first["action_lease_expires_at"] == pytest.approx(100.18)
    _, _, _, _, second = env.step(HCRAction.ACCELERATE)
    assert now[0] == pytest.approx(100.2)
    assert second["action_interval_ms"] == pytest.approx(100)
    assert second["action_source_sequence_id"] == first["source_sequence_id"]
    assert second["action_lease_expires_at"] == pytest.approx(first["observation_captured_at"] + .2)
    assert env.transport.releases == 0


def test_uncertain_distance_is_logged_as_candidate_not_measurement(clocked_env):
    from dawn_rl.race_vision import ProgressReward

    env, _, _ = clocked_env
    env.reward = ProgressReward(missing_grace_seconds=1.0)
    env.reward.reset(env._decision.reading, env._decision.captured_at)
    original_latest = env.capture.latest

    def uncertain(**kwargs):
        sample = original_latest(**kwargs)
        if kwargs.get("after_sequence", -1) >= 0:
            sample.reading.confidence = 0.4
            sample.reading.distance_m = 999.0
        return sample

    env.capture.latest = uncertain
    _, reward, _, _, info = env.step(HCRAction.ACCELERATE)
    assert reward == 0 and info["reward_deferred"]
    assert info["reward_deferred_seconds"] > 0
    assert info["distance_m"] is None and info["raw_distance_m"] == 999.0
    assert info["distance_confidence"] == 0.4
    assert env.reward.distance_m == 1.0


def test_capture_metrics_exclude_menu_and_optimizer_pause_time():
    capture = RaceCapture.__new__(RaceCapture)
    capture._condition = threading.Condition()
    capture._thread_qos = {}
    capture._preprocessor = SimpleNamespace(qos={})
    def metric_row(captured, published, state):
        return (captured, published, state, (published,)*8, (0.0, 0.0), (None, None, None))
    capture._metrics = deque([
        metric_row(1.0, 1.1, "menu"),
        *[metric_row(10.0 + i / 30, 10.002 + i / 30, "gameplay") for i in range(31)],
        metric_row(20.0, 20.2, "paused"),
    ])
    metrics = capture.metrics(started_at=10.0, ended_at=11.0)
    assert metrics["observations_processed"] == 31
    assert metrics["observed_source_hz"] == pytest.approx(30.0)
    assert metrics["publication_age_p95_ms"] == pytest.approx(2.0)


def test_source_cadence_accepts_submillisecond_jitter_without_catchup():
    cadence = _SourceCadence(1 / 30)
    assert cadence.select(100.0)
    assert not cadence.select(100.0 + 1 / 60)
    assert cadence.select(100.0 + 1 / 30 - 0.0005)
    assert not cadence.select(100.0 + 1 / 30 + 0.001)
    assert cadence.select(100.2)  # Missed slots yield one actual observation.
    assert not cadence.select(100.201)
    assert not cadence.select(100.216)
    assert cadence.select(100.0 + 7 / 30)


@pytest.fixture
def run_capture_synchronously(monkeypatch):
    """Exercise the real worker against controlled arrival and source clocks."""
    import dawn_rl.live_env as module
    now = [99.0]

    class Stop:
        stopped = False

        def set(self):
            self.stopped = True

        def is_set(self):
            return self.stopped

        def wait(self, timeout):
            now[0] += timeout
            return self.stopped

    class ManualThread:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(module, "time", SimpleNamespace(
        monotonic=lambda: now[0], thread_time_ns=time.thread_time_ns))
    monkeypatch.setattr(module, "threading", SimpleNamespace(
        Condition=threading.Condition, Event=Stop,
        Thread=lambda **kwargs: (ManualThread(**kwargs)
                                 if kwargs.get("name") == "dawn-race-perception"
                                 else threading.Thread(**kwargs))))

    def run(captures, states=None, timing=None):
        frames = deque()
        states = states or ["gameplay"] * len(captures)
        for sequence, (captured_at, state) in enumerate(zip(captures, states)):
            pixels = np.zeros((16, 32, 3), np.uint8)
            pixels[..., 0] = {"gameplay": 2, "terminal": 4, "unknown": 5}[state]
            pixels[..., 2] = sequence
            frames.append(SimpleNamespace(pixels=pixels, captured_at=captured_at,
                                          received_at=captured_at + .005, sequence_id=sequence))
        seen = []

        class Source:
            def read_latest(self, timeout):
                if not frames:
                    capture._stop.set()
                    return None
                frame = frames.popleft()
                now[0] = max(now[0], frame.received_at)
                return frame

        class TrackedVision(Vision):
            def analyze(self, pixels):
                seen.append(int(pixels[0, 0, 2]))
                return super().analyze(pixels)

        capture = RaceCapture(Source(), TrackedVision(), CALIBRATION, timing)
        try:
            capture._run()
        finally:
            capture._preprocessor.close()
        return capture, seen

    return run


def test_arrival_driven_worker_samples_60hz_source_at_30hz_without_poll_delay(run_capture_synchronously):
    captures = [100.0 + i / 60 + (-0.0005 if i and i % 2 == 0 else 0) for i in range(61)]
    capture, seen = run_capture_synchronously(captures)
    assert capture._error is None
    assert seen == list(range(0, 61, 2))
    assert [row[0] for row in capture._metrics] == [captures[i] for i in seen]
    assert capture._latest.valid_frames == 4
    assert capture._latest.invalidations == 0
    assert capture.metrics()["observed_source_hz"] == pytest.approx(30.0, rel=.001)
    # Each selected arrival is processed immediately: no second 30 Hz wait
    # adds up to one native frame period to its five-millisecond source age.
    assert capture.metrics()["publication_age_p95_ms"] == pytest.approx(5.0)


def test_source_slot_skip_retains_gap_invalidation_without_catchup(run_capture_synchronously):
    captures = [100.0, 100.0 + 1 / 60, 100.0 + 1 / 30, 100.2, 100.201, 100.0 + 7 / 30]
    capture, seen = run_capture_synchronously(captures)
    assert capture._error is None
    assert seen == [0, 2, 3, 5]
    assert capture._latest.generation == 2
    assert capture._latest.invalidations == 1
    assert capture._latest.valid_frames == 2


def test_fresh_head_processes_native_arrivals_with_thirty_hz_history(run_capture_synchronously):
    captures = [100.0 + i / 60 for i in range(61)]
    timing = TimingConfig(capture_hz=60, history_hz=30)
    capture, seen = run_capture_synchronously(captures, timing=timing)
    assert capture._error is None
    assert seen == list(range(61))
    assert capture.metrics()["observed_source_hz"] == pytest.approx(60)
    assert capture._latest.frame_sequence_ids == (54, 56, 58, 60)
    assert capture._latest.frame_timestamps == pytest.approx(tuple(captures[i] for i in (54, 56, 58, 60)))
    assert capture._latest.valid_frames == 4
    assert capture.metrics()["publication_age_p95_ms"] == pytest.approx(5)


def test_recent_metadata_is_bounded_and_retains_history_holes_beyond_metric_reset(run_capture_synchronously):
    captures = [100.0 + i / 60 for i in range(61) if i not in (50, 51, 52)]
    capture, _ = run_capture_synchronously(captures, timing=TimingConfig(capture_hz=60, history_hz=30))
    trace = capture.recent_metadata()
    assert len(trace) == 32
    assert trace[-1]["captured_at"] == captures[-1]
    assert any(frame["valid_frames"] < 4 and frame["invalidations"] == 0 for frame in trace)
    assert max(right["captured_at"] - left["captured_at"] for left, right in zip(trace, trace[1:])) > 0.05
    assert all(len(frame["frame_timestamps"]) <= 4 for frame in trace)
    capture.reset_metrics()
    capture.invalidate()
    assert capture.recent_metadata() == trace
    trace[-1]["frame_timestamps"].clear()
    assert len(capture.recent_metadata()[-1]["frame_timestamps"]) == 4
    json.dumps(capture.recent_metadata(), allow_nan=False)


def test_fresh_head_does_not_discard_arrival_after_missing_native_frame(run_capture_synchronously):
    captures = [100.0 + i / 60 for i in range(13) if i != 10]
    capture, seen = run_capture_synchronously(captures, timing=TimingConfig(capture_hz=60, history_hz=30))
    assert capture._error is None
    assert len(seen) == len(captures)
    assert capture._latest.valid_frames == 4
    assert capture._latest.captured_at == captures[-1]
    assert capture._latest.invalidations == 0
    # A single absent native frame is a real 33 ms gap, not a manufactured
    # 50 ms gap from discarding the next arrival to fill a 30 Hz slot.
    assert capture.metrics()["source_interval_max_ms"] == pytest.approx(1000 / 30)


def test_fresh_head_restarts_warmup_after_source_gap(run_capture_synchronously):
    captures = [100.0 + i / 60 for i in range(8)] + [100.3]
    capture, _ = run_capture_synchronously(captures, timing=TimingConfig(capture_hz=60, history_hz=30))
    assert capture._error is None
    assert capture._latest.generation == 2
    assert capture._latest.invalidations == 1
    assert capture._latest.valid_frames == 1
    assert capture._latest.frame_sequence_ids == (8, 8, 8, 8)


def test_source_gap_before_terminal_remains_invalid(run_capture_synchronously):
    capture, seen = run_capture_synchronously(
        [100.0, 100.0 + 1 / 30, 100.2], ["gameplay", "gameplay", "terminal"])
    assert capture._error is None and seen == [0, 1, 2]
    assert capture._latest.reading.state == "terminal"
    assert capture._latest.invalidations == 1


def test_hidden_invalid_screen_before_terminal_discards_action(clocked_env):
    env, now, snapshot = clocked_env
    previous_latest = env.capture.latest

    def terminal_after_unknown(**kwargs):
        if kwargs.get("after_sequence", -1) < 0:
            return previous_latest(**kwargs)
        sample = snapshot(3, now[0] - 0.005)
        sample.reading.state = "terminal"
        return replace(sample, invalidations=1)

    env.capture.latest = terminal_after_unknown
    with pytest.raises(LiveEnvironmentError, match="invalid screen or source gap"):
        env.step(HCRAction.ACCELERATE)
    assert env.transport.releases == 1


def test_terminal_between_decisions_extends_previous_action_without_dispatch(clocked_env):
    env, now, snapshot = clocked_env
    env.step(HCRAction.ACCELERATE)
    now[0] = 100.06
    terminal = snapshot(3, 100.055)
    terminal.reading.state, terminal.reading.terminal_reason = "terminal", "crash"
    terminal.reading.distance_m = None
    env.capture.sample = replace(terminal, generation=2)
    with pytest.raises(TerminalBeforeDispatch) as caught:
        env.step(HCRAction.BRAKE_REVERSE)
    assert caught.value.reward == -1.0
    assert caught.value.info["game_state"] == "terminal"
    assert "action_accepted" not in caught.value.info
    assert len(env.transport.applied) == 1
    assert env.transport.releases == 1 and env._decision is None


@pytest.mark.parametrize("cause", ["invalidation", "expired_lease", "no_previous_action"])
def test_untrusted_terminal_before_dispatch_discards_episode(clocked_env, cause):
    env, now, snapshot = clocked_env
    env.step(HCRAction.ACCELERATE)
    now[0] = 100.09 if cause == "expired_lease" else 100.06
    terminal = snapshot(3, now[0] - 0.005)
    terminal.reading.state = "terminal"
    env.capture.sample = replace(terminal, generation=2, invalidations=int(cause == "invalidation"))
    if cause == "no_previous_action":
        env._actions.clear()
    with pytest.raises(LiveEnvironmentError):
        env.step(HCRAction.BRAKE_REVERSE)
    assert len(env.transport.applied) == 1 and env.transport.releases == 1


def test_inflight_pre_action_frame_is_skipped_until_post_action_source(clocked_env):
    env, now, snapshot = clocked_env
    original_latest = env.capture.latest
    waits = []

    def latest(*, after_sequence=-1, timeout=0.25):
        if after_sequence < 0:
            return original_latest(after_sequence=after_sequence, timeout=timeout)
        waits.append(after_sequence)
        if len(waits) == 1:
            return snapshot(2, 100.000)  # Dispatch ack was100.001.
        return snapshot(3, now[0] - 0.005)

    env.capture.latest = latest
    _, _, _, _, info = env.step(HCRAction.ACCELERATE)
    assert waits == [1, 2]
    assert info["source_sequence_id"] == 3
    assert info["observation_captured_at"] > info["scheduled_at"]


def test_missing_post_action_frame_cannot_extend_lease(clocked_env):
    env, now, snapshot = clocked_env
    original_latest = env.capture.latest

    def latest(*, after_sequence=-1, timeout=0.25):
        if after_sequence < 0:
            return original_latest(after_sequence=after_sequence, timeout=timeout)
        now[0] += timeout
        return snapshot(after_sequence + 1, 100.000)

    env.capture.latest = latest
    with pytest.raises(LiveEnvironmentError, match="no post-action observation"):
        env.step(HCRAction.ACCELERATE)
    assert now[0] == pytest.approx(100.08)
    assert env.transport.releases == 1


def test_stale_post_action_frame_waits_for_fresh_successor_within_original_lease(clocked_env):
    env, now, snapshot = clocked_env
    original_latest = env.capture.latest
    waits = []

    def latest(*, after_sequence=-1, timeout=0.25):
        if after_sequence < 0:
            return original_latest(after_sequence=after_sequence, timeout=timeout)
        waits.append((after_sequence, timeout))
        if len(waits) == 1:
            now[0] = 100.060
            return snapshot(2, 100.002)  # Post-ack but now58ms old.
        now[0] = 100.065
        return snapshot(3, 100.055)

    env.capture.latest = latest
    _, _, _, _, info = env.step(HCRAction.ACCELERATE)
    assert info["source_sequence_id"] == 3
    assert [sequence for sequence, _ in waits] == [1, 2]
    assert waits[1][1] == pytest.approx(0.020)  # Original lease still ends100.080.
    assert info["action_lease_expires_at"] == pytest.approx(100.080)
    assert len(env.transport.applied) == 1 and env.transport.releases == 0


@pytest.mark.parametrize("selection_limit,input_limit,age,expected_sequence", [
    (.020, .060, .0364, 3),  # The original selection budget still rejects it.
    (.040, .060, .0364, 2),  # Explicit additional headroom admits this frame.
    (.040, .060, .0410, 3),  # The new selection bound remains enforced.
    (.040, .030, .0364, 3),  # Input freshness remains an independent upper bound.
])
def test_configured_visual_selection_preserves_slot_and_lease(
        clocked_env, selection_limit, input_limit, age, expected_sequence):
    env, now, snapshot = clocked_env
    env.config = replace(env.config, max_visual_selection_age_seconds=selection_limit,
                         diagnostic_trace=True)
    env._selection_trace, env._selection_trace_total = deque(maxlen=1024), 0
    env.timing = TimingConfig(capture_hz=60, history_hz=30, control_hz=20,
                              max_frame_age_seconds=input_limit, max_action_age_seconds=.2)
    env.visual_reward = SimpleNamespace(observe=lambda *args, **kwargs: 0.0, last_info={})
    original_latest = env.capture.latest
    waits = []

    def latest(*, after_sequence=-1, timeout=.25):
        if after_sequence < 0:
            return original_latest(after_sequence=after_sequence, timeout=timeout)
        waits.append((after_sequence, timeout))
        now[0] = 100.065 if len(waits) == 1 else 100.075
        return snapshot(after_sequence+1, now[0]-(age if len(waits) == 1 else .005))

    env.capture.latest = latest
    _, _, _, _, info = env.step(HCRAction.ACCELERATE)
    assert info["source_sequence_id"] == expected_sequence
    assert info["action_lease_expires_at"] == pytest.approx(100.180)
    assert env._next_tick == pytest.approx(100.100)
    assert waits[0][1] == pytest.approx(.050)
    if len(waits) == 2:
        assert waits[1][1] == pytest.approx(.035)
    assert len(env.transport.applied) == 1 and env.transport.releases == 0
    assert [row['reason'] for row in env._selection_trace] == (
        ['selected'] if expected_sequence == 2 else ['stale', 'selected'])
    assert env._selection_trace[0]['observed_at'] == pytest.approx(100.065)
    assert env._selection_trace[0]['age_seconds'] == pytest.approx(age)
    assert env._selection_trace[0]['selection_limit_seconds'] == min(selection_limit, input_limit)
    assert env._selection_trace[0]['outcome_deadline'] == pytest.approx(100.100)
    with pytest.raises(LiveEnvironmentError, match='halted'):
        env.selection_trace_snapshot()
    env._halted = True
    assert env.selection_trace_snapshot()['entries'] == list(env._selection_trace)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True])
def test_visual_selection_age_must_be_finite_and_positive(value):
    with pytest.raises(ValueError, match="max_visual_selection_age_seconds"):
        LiveEnvConfig(max_visual_selection_age_seconds=value)


@pytest.mark.parametrize('value', [0, 1, None, 'true'])
def test_diagnostic_trace_requires_actual_boolean(value):
    with pytest.raises(ValueError, match='diagnostic_trace'):
        LiveEnvConfig(diagnostic_trace=value)


def test_unknown_screen_is_never_tapped_or_given_reward():
    transport = Transport("unknown")
    env = LiveRaceEnv(transport, Vision(), Reward(), CALIBRATION,
                      config=LiveEnvConfig(reset_timeout_seconds=0.15))
    try:
        with pytest.raises(LiveEnvironmentError, match="reset"):
            env.reset()
        assert not any(event[0] in {"apply", "tap"} for event in transport.events)
    finally:
        env.close()


def test_unverified_terminal_restart_is_rejected():
    transport = Transport("terminal")
    env = LiveRaceEnv(transport, Vision(), Reward(), CALIBRATION)
    try:
        with pytest.raises(LiveEnvironmentError, match="calibrated"):
            env.reset()
    finally:
        env.close()


def test_capture_propagates_stream_failure_and_clears_on_hidden_invalid_frame():
    transport = Transport("gameplay")
    capture = RaceCapture(transport, Vision(), CALIBRATION)
    try:
        first = capture.latest()
        transport.state = "unknown"
        invalid = capture.latest(after_sequence=first.sequence_id)
        assert invalid.images is None
        assert invalid.invalidations > first.invalidations
        transport.state = "terminal"
        terminal = capture.latest(after_sequence=invalid.sequence_id)
        assert terminal.invalidations == invalid.invalidations
        transport.state = "gameplay"
        resumed = capture.latest(after_sequence=terminal.sequence_id)
        assert resumed.generation > first.generation and resumed.valid_frames == 1
        transport.failed = True
        with pytest.raises(LiveEnvironmentError, match="perception"):
            capture.latest(after_sequence=resumed.sequence_id)
    finally:
        capture.close()


def test_duplicate_source_frames_are_not_counted_as_capture_rate():
    transport = Transport("gameplay")
    capture = RaceCapture(transport, Vision(), CALIBRATION)
    try:
        first = capture.latest()
        transport.freeze_sequence = True
        with pytest.raises(LiveEnvironmentError, match="perception"):
            capture.latest(after_sequence=first.sequence_id)
    finally:
        capture.close()


def test_close_stops_worker_and_releases_controls(live):
    env, transport = live
    env.reset()
    env.close()
    assert transport.closed and not env.capture._thread.is_alive()


@pytest.mark.parametrize("kwargs", [{"reset_timeout_seconds": 0}, {"frame_timeout_seconds": float("inf")},
                                   {"max_episode_seconds": True}])
def test_invalid_environment_timeouts_rejected(kwargs):
    with pytest.raises(ValueError):
        LiveEnvConfig(**kwargs)


class RenewableTransport(Transport):
    """Independent synthetic stream generations sharing a stopped game state."""

    def __init__(self, state="menu"):
        super().__init__(state)
        self.close_failure_code = None
        self.close_bridge_alive = False
        self.close_guardian_alive = False

    def release(self):
        if self.failed:
            raise RuntimeError("test transport health failure")
        return super().release()

    def diagnostics(self):
        return {"failure_code": self.close_failure_code if self.closed else None,
                "closed": self.closed, "stop_requested": self.closed,
                "bridge_alive": self.close_bridge_alive if self.closed else True,
                "guardian_alive": self.close_guardian_alive if self.closed else True}


def renewable_env():
    old = RenewableTransport()
    created = []
    vision = Vision()
    vision.close_count = 0

    def close_vision():
        vision.close_count += 1

    vision.close = close_vision

    def factory():
        assert old.closed
        current = RenewableTransport("paused")
        created.append(current)
        return current

    env = LiveRaceEnv(old, vision, Reward(), CALIBRATION, transport_factory=factory)
    return env, old, created, vision


def test_new_episode_renews_source_only_after_halt_preserving_previous_metrics():
    env, old, created, vision = renewable_env()
    try:
        _, first = env.reset()
        assert first["episode_id"] == 1 and first["stream_epoch"] == 0
        assert created == []  # The initial source is already fresh.
        for _ in range(3):
            env.step(HCRAction.ACCELERATE)
        env.halt()
        old_capture = env.capture
        metrics = env.metrics()
        old_sequence = old.sequence
        assert metrics["observations_processed"] >= 3 and metrics["stream_epoch"] == 0
        assert not old.closed and created == []  # Halt/metric harvest do not replace the source.
        _, second = env.reset()
        assert len(created) == 1 and env.transport is created[0]
        assert old.closed and not old_capture._thread.is_alive()
        assert env.capture is not old_capture and env.capture.vision is vision
        assert vision.close_count == 0  # Reused calibrated perception survives stream renewal.
        assert second["episode_id"] == 2 and second["stream_epoch"] == 1
        assert second["history_valid_frames"] == 4 and second["distance_m"] == 0
        assert len(set(second["history_frame_sequence_ids"])) == 4
        assert second["source_sequence_id"] < old_sequence  # A new source sequence origin is accepted.
        assert env.metrics()["stream_epoch"] == 1
        assert ("tap", 1260, 470) in created[0].events
        assert not any(event[0] == "apply" for event in created[0].events)
    finally:
        env.close()
    assert vision.close_count == 1 and all(item.closed for item in created)


@pytest.mark.parametrize("problem", ["not_halted", "latched_failure", "gameplay", "unknown", "stream_failed"])
def test_episode_renewal_never_masks_a_failed_or_unverified_boundary(problem):
    env, old, created, _ = renewable_env()
    try:
        env.reset()
        env.halt()
        if problem == "not_halted":
            env._halted = False
        elif problem == "latched_failure":
            env._failure_diagnostics = {"failure_latched": True}
        elif problem in {"gameplay", "unknown"}:
            old.state = problem
            if problem == "unknown":
                env.config = replace(env.config, reset_timeout_seconds=.1)
        else:
            old.failed = True
        with pytest.raises(RuntimeError):
            env.reset()
        assert created == [] and not old.closed
        assert env._episode == 1 and env._stream_epoch == 0
    finally:
        old.failed = False
        env.close()


def test_prepare_timing_retry_allows_stream_renewal_after_confirmed_halt():
    env, old, created, _ = renewable_env()
    try:
        env.reset()
        env._failure_diagnostics = {"failure_latched": True, "failure_kind": "timing"}
        env._failure_frames = (("current", {}, None),)
        env.halt()
        env.prepare_timing_retry()
        assert env._failure_diagnostics is None and env._failure_frames is None
        env.reset()
        assert len(created) == 1 and old.closed
        assert env._episode == 2 and env._stream_epoch == 1
    finally:
        env.close()


@pytest.mark.parametrize("case", ["not_halted", "environment", "halt", "stream_renewal", "missing_kind"])
def test_prepare_timing_retry_rejects_unhalted_or_non_timing_failure(case):
    env, _, created, _ = renewable_env()
    try:
        env.reset()
        env.halt()
        if case == "not_halted":
            env._halted = False
            env._failure_diagnostics = {"failure_latched": True, "failure_kind": "timing"}
        elif case == "missing_kind":
            env._failure_diagnostics = {"failure_latched": True}
        else:
            env._failure_diagnostics = {"failure_latched": True, "failure_kind": case}
        with pytest.raises(LiveEnvironmentError):
            env.prepare_timing_retry()
        assert env._failure_diagnostics is not None and created == []
    finally:
        env.close()


def scripted_stopped_boundary(clocked_env, monkeypatch, states, *, stale=False, fail_read=None):
    """Exercise boundary confirmation with a clock, without threads or menus."""
    import dawn_rl.live_env as module
    env, now, snapshot = clocked_env
    old, capture = env.transport, env.capture
    env._halted = True
    env._vision, env._calibration = object(), CALIBRATION
    reads, events = [], []
    capture._error = None
    capture.close = lambda: events.append("capture_closed")
    old.close = lambda: events.append("transport_closed")
    old.diagnostics = lambda: {"failure_code": None, "closed": "transport_closed" in events,
                              "stop_requested": True, "bridge_alive": False, "guardian_alive": False}
    replacement = SimpleNamespace(close=lambda: events.append("replacement_closed"))

    def latest(*, after_sequence=-1, timeout=.25):
        assert not events  # No close or new transport while the screen is unverified.
        now[0] += min(.01, timeout)
        if fail_read is not None and reads:
            raise fail_read
        state = states[min(len(reads), len(states) - 1)]
        reads.append(state)
        sample = snapshot(len(reads), now[0] - (.5 if stale else .001))
        reasons = {"revive": "revive_prompt", "obscured": "revive_prompt_obscured"}
        sample.reading.state = "terminal" if state in reasons else state
        sample.reading.terminal_reason = reasons.get(state)
        return sample

    def factory():
        assert reads[-1] == "paused"
        assert events == ["capture_closed", "transport_closed"]
        events.append("replacement_created")
        return replacement

    capture.latest = latest
    env._transport_factory = factory
    monkeypatch.setattr(module, "RaceCapture", lambda *args, **kwargs: SimpleNamespace())
    return env, now, reads, events, old, replacement


def test_episode_renewal_waits_for_fresh_stopped_frame_after_transient_unknown(clocked_env, monkeypatch):
    env, now, reads, events, old, replacement = scripted_stopped_boundary(
        clocked_env, monkeypatch, ["unknown", "unknown", "paused"])
    deadline = now[0] + .1
    env._renew_episode_stream(deadline)
    assert reads == ["unknown", "unknown", "paused"]
    assert events == ["capture_closed", "transport_closed", "replacement_created"]
    assert env.transport is replacement and env._stream_epoch == 1
    assert now[0] < deadline and old.applied == []


def test_permanent_unknown_boundary_uses_original_deadline_without_replacement(clocked_env, monkeypatch):
    env, now, reads, events, old, _ = scripted_stopped_boundary(clocked_env, monkeypatch, ["unknown"])
    deadline = now[0] + .035
    with pytest.raises(LiveEnvironmentError, match="reset deadline reached while verifying stopped stream"):
        env._renew_episode_stream(deadline)
    assert now[0] == pytest.approx(deadline) and len(reads) >= 3
    assert events == [] and old.applied == [] and env._stream_epoch == 0
    assert env.diagnostics()["renewal_stage"] == "stopped_frame"
    assert env.diagnostics()["current"]["state"] == "unknown"


@pytest.mark.parametrize("state", ["gameplay", "revive", "obscured"])
def test_active_or_revive_boundary_is_rejected_without_settling_wait(clocked_env, monkeypatch, state):
    env, now, reads, events, old, _ = scripted_stopped_boundary(clocked_env, monkeypatch, [state, "paused"])
    with pytest.raises(LiveEnvironmentError, match="currently verified stopped gameplay"):
        env._renew_episode_stream(now[0] + 1)
    assert reads == [state] and events == [] and old.applied == []


def scripted_revive_readiness(clocked_env, states):
    """Fresh source frames and real menu post-frame checks on a bounded fake clock."""
    env, now, snapshot = clocked_env
    reads, taps = [], []
    env.controls = RaceControls(revive_dismiss=(1670, 140), terminal_restart=(1640, 690))
    env.capture.invalidate = lambda: None
    env.capture.reset_metrics = lambda: None

    def latest(*, after_sequence=-1, timeout=.25):
        now[0] += min(.1, timeout)
        state = states[min(len(reads), len(states) - 1)]
        reads.append(state)
        sample = snapshot(len(reads), now[0] - .001)
        reasons = {"revive": "revive_prompt", "obscured": "revive_prompt_obscured"}
        sample.reading.state = "terminal" if state in reasons else state
        sample.reading.terminal_reason = reasons.get(state)
        sample.reading.distance_m = 0.0 if state == "gameplay" else None
        return sample

    def tap(x, y):
        # Positively recognized body alone never permits a menu click.
        assert reads[-1] not in {"obscured", "unknown"}
        taps.append(((x, y), reads[-1]))

    env.capture.latest = latest
    env.transport.tap = tap
    return env, now, reads, taps


def test_halt_waits_for_ready_revive_then_verifies_stopped_after_one_x(clocked_env):
    env, now, reads, taps = scripted_revive_readiness(
        clocked_env, ["obscured", "obscured", "revive", "obscured", "terminal"])
    started = now[0]
    env.halt()
    assert reads == ["obscured", "obscured", "revive", "obscured", "terminal"]
    assert taps == [(env.controls.revive_dismiss, "revive")]
    assert env._halted and now[0] - started < env.config.pause_timeout_seconds


@pytest.mark.parametrize("operation", ["halt", "reset"])
def test_persistent_obscured_revive_expires_original_deadline_without_tap(clocked_env, operation):
    env, now, reads, taps = scripted_revive_readiness(clocked_env, ["obscured"])
    started = now[0]
    bound = env.config.pause_timeout_seconds if operation == "halt" else env.config.reset_timeout_seconds
    with pytest.raises(LiveEnvironmentError, match="could not verify stopped|reset did not reach"):
        getattr(env, operation)()
    assert bound <= now[0] - started <= bound + .2
    assert taps == [] and env.transport.applied == [] and not env._halted
    if operation == "halt":
        diagnostic = env.diagnostics()
        assert diagnostic["halt_stage"] == "timeout"
        assert diagnostic["current"]["terminal_reason"] == "revive_prompt_obscured"


@pytest.mark.parametrize("operation", ["halt", "reset"])
def test_ignored_revive_x_never_retried_after_unknown_or_obscured_interlude(clocked_env, operation):
    env, now, reads, taps = scripted_revive_readiness(
        clocked_env, ["obscured", "revive", "unknown", "obscured", "revive"])
    started = now[0]
    bound = env.config.pause_timeout_seconds if operation == "halt" else env.config.reset_timeout_seconds
    with pytest.raises(LiveEnvironmentError, match="could not verify stopped|reset did not reach"):
        getattr(env, operation)()
    assert bound <= now[0] - started <= bound + .2
    assert taps == [(env.controls.revive_dismiss, "revive")]
    assert not env._halted and env.transport.applied == []


@pytest.mark.parametrize('bad_distance', [None, 0.0])
def test_restart_waits_without_input_for_readable_baseline_and_real_history(clocked_env, bad_distance):
    env, _, reads, taps = scripted_revive_readiness(clocked_env, ['paused', 'gameplay'])
    latest = env.capture.latest
    def settling(**kwargs):
        sample = latest(**kwargs)
        if sample.sequence_id == 2:
            sample.reading.distance_m = bad_distance
            sample.reading.confidence = .4
            return replace(sample, valid_frames=1, images=None)
        return sample
    env.capture.latest = settling
    _, info = env.reset()
    assert reads == ['paused', 'gameplay', 'gameplay']
    assert info['reward_baseline']['source_sequence_id'] == 3
    assert taps == [(env.controls.restart, 'paused')] and env.transport.applied == []


def test_restart_never_uses_an_unreadable_distance_as_zero(clocked_env):
    env, now, _, taps = scripted_revive_readiness(clocked_env, ['paused', 'gameplay'])
    env.config = replace(env.config, reset_timeout_seconds=.55)
    latest = env.capture.latest
    def unreadable(**kwargs):
        sample = latest(**kwargs)
        sample.reading.distance_m = None
        return sample
    env.capture.latest = unreadable
    started = now[0]
    with pytest.raises(LiveEnvironmentError, match='reset did not reach'):
        env.reset()
    assert now[0] - started <= .55 + 1e-8
    assert env._decision is None and not env.transport.applied
    assert taps == [(env.controls.restart, 'paused')]


def test_reset_waits_for_ready_revive_before_normal_new_race_path(clocked_env):
    env, now, reads, taps = scripted_revive_readiness(
        clocked_env, ["obscured", "obscured", "revive", "terminal", "menu", "gameplay"])
    _, info = env.reset()
    assert taps == [(env.controls.revive_dismiss, "revive"),
                    (env.controls.terminal_restart, "terminal"), (env.controls.start, "menu")]
    assert info["distance_m"] == 0 and info["history_valid_frames"] == 4
    assert info["game_state"] == "gameplay"


def test_stale_unknown_boundary_fails_instead_of_waiting_for_a_later_good_frame(clocked_env, monkeypatch):
    env, now, reads, events, old, _ = scripted_stopped_boundary(
        clocked_env, monkeypatch, ["unknown", "paused"], stale=True)
    with pytest.raises(LiveEnvironmentError, match="stale"):
        env._renew_episode_stream(now[0] + 1)
    assert reads == ["unknown"] and events == [] and old.applied == []


def test_capture_failure_during_boundary_settling_is_not_retried(clocked_env, monkeypatch):
    failure = LiveEnvironmentError("capture failed during stopped-frame wait")
    env, now, reads, events, old, _ = scripted_stopped_boundary(
        clocked_env, monkeypatch, ["unknown", "paused"], fail_read=failure)
    with pytest.raises(LiveEnvironmentError, match="capture failed") as caught:
        env._renew_episode_stream(now[0] + 1)
    assert caught.value is failure
    assert reads == ["unknown"] and events == [] and old.applied == []


@pytest.mark.parametrize("problem", ["failure_code", "bridge_alive", "guardian_alive", "missing_diagnostics"])
def test_episode_renewal_requires_confirmed_clean_shutdown(problem):
    env, old, created, _ = renewable_env()
    try:
        env.reset()
        env.halt()
        if problem == "failure_code":
            old.close_failure_code = "independent_release_unconfirmed"
        elif problem == "bridge_alive":
            old.close_bridge_alive = True
        elif problem == "guardian_alive":
            old.close_guardian_alive = True
        else:
            old.diagnostics = None
        with pytest.raises(LiveEnvironmentError, match="cleanup"):
            env.reset()
        assert old.closed and not env.capture._thread.is_alive()
        assert created == [] and env._stream_epoch == 0
        assert env.diagnostics()["renewal_stage"] == "cleanup_verification"
    finally:
        env.close()


def test_episode_factory_failure_leaves_old_workers_closed_and_no_new_gameplay():
    env, old, created, vision = renewable_env()
    try:
        env.reset()
        env.halt()

        def failed_factory():
            raise RuntimeError("test startup failed")

        env._transport_factory = failed_factory
        with pytest.raises(RuntimeError, match="startup failed"):
            env.reset()
        assert old.closed and not env.capture._thread.is_alive()
        assert created == [] and env.transport is old
        # The already-confirmed halt remains true while the old transport is
        # retired. Factory failure has not resumed gameplay or opened input.
        assert env._decision is None and env._halted and env._stream_retired
        diagnostic = env.diagnostics()
        assert diagnostic["failure_kind"] == "stream_renewal"
        assert diagnostic["renewal_stage"] == "transport_create"
        assert diagnostic["current"]["state"] == "paused"
        assert diagnostic["recent_frames"] and diagnostic["stream_epoch"] == 0
        with pytest.raises(LiveEnvironmentError, match="closed"):
            env.halt()  # Collector cleanup may fail after the old stream closed.
        assert env.diagnostics() == diagnostic  # Original cause is retained.
    finally:
        env.close()
    assert vision.close_count == 1


def test_replacement_capture_failure_closes_new_transport(monkeypatch):
    import dawn_rl.live_env as module
    env, old, created, vision = renewable_env()
    try:
        env.reset()
        env.halt()
        original_capture = env.capture

        def failed_capture(*args, **kwargs):
            raise RuntimeError("test capture construction failed")

        monkeypatch.setattr(module, "RaceCapture", failed_capture)
        with pytest.raises(RuntimeError, match="capture construction failed"):
            env.reset()
        assert old.closed and not original_capture._thread.is_alive()
        assert len(created) == 1 and created[0].closed
        assert env.transport is created[0] and env.capture is original_capture
        assert env._decision is None and env._stream_epoch == 0
        assert env.diagnostics()["renewal_stage"] == "capture_create"
    finally:
        env.close()
    assert vision.close_count == 1


def test_episode_stream_creation_does_not_restart_reset_deadline(monkeypatch):
    import dawn_rl.live_env as module
    env, old, created, _ = renewable_env()
    try:
        env.reset()
        env.halt()
        original_factory = env._transport_factory
        original_monotonic = time.monotonic
        delayed = [False]

        def factory():
            replacement = original_factory()
            delayed[0] = True
            return replacement

        env._transport_factory = factory
        # Only the environment's reset clock changes; the synthetic source and
        # capture worker continue using the real clocks imported by this test.
        monkeypatch.setattr(module, "time", SimpleNamespace(
            monotonic=lambda: original_monotonic() + (20 if delayed[0] else 0),
            thread_time_ns=time.thread_time_ns))
        with pytest.raises(LiveEnvironmentError, match="reset deadline"):
            env.reset()
        assert len(created) == 1
        assert not any(event[0] in {"tap", "apply"} for event in created[0].events)
        assert env._episode == 1
        assert env.diagnostics()["renewal_stage"] == "reset_budget"
    finally:
        env.close()


def test_episode_renewal_does_not_hide_capture_failure_during_shutdown():
    env, old, created, _ = renewable_env()
    try:
        env.reset()
        env.halt()
        original_close = env.capture.close

        def close_with_late_failure():
            original_close()
            env.capture._error = LiveEnvironmentError("test provenance failure during shutdown")

        env.capture.close = close_with_late_failure
        with pytest.raises(LiveEnvironmentError, match="failed capture cleanup"):
            env.reset()
        assert old.closed and not env.capture._thread.is_alive()
        assert created == []
        assert env.diagnostics()["renewal_stage"] == "cleanup_verification"
    finally:
        env.close()


def test_renewal_diagnostics_are_bounded_sanitized_and_preserve_original_failure():
    from dawn_rl.live_env import sanitize_environment_diagnostics
    dirty = {"failure_latched": True, "failure_kind": "stream_renewal",
             "renewal_stage": "private-session-token", "stream_epoch": -1,
             "message": "private-session-token", "authorization": "private-session-token",
             "recent_frames": [{"state": "private-session-token"}] * 100}
    clean = sanitize_environment_diagnostics(dirty)
    assert clean["renewal_stage"] == "unknown" and clean["stream_epoch"] is None
    assert len(clean["recent_frames"]) == 32
    assert "private-session-token" not in json.dumps(clean)
    env = LiveRaceEnv.__new__(LiveRaceEnv)
    env._failure_diagnostics = {"failure_latched": True, "failure_kind": "timing"}
    env._latch_renewal_failure("transport_create", None, None)
    assert env._failure_diagnostics == {"failure_latched": True, "failure_kind": "timing"}
