from dataclasses import replace
import threading
import time

import numpy as np
import pytest

from dawn_rl.hcr import HCRAction
from dawn_rl.hud_observations import HudCalibration, HudObservationBuilder
from dawn_rl.realtime import (
    ControlLoop, ExpiringControlSink, FramePacket, ObservationMailbox, TimingConfig,
    next_deadline, normalized_action, run_controller,
)


class Clock:
    def __init__(self, now=10.1):
        self.now = now

    def __call__(self):
        return self.now


class Sink:
    def __init__(self, clock=None, dispatch_delay=0.0, close_error=False):
        self.clock = clock
        self.dispatch_delay = dispatch_delay
        self.applied = []
        self.releases = 0
        self.closed = False
        self.close_error = close_error

    def apply(self, action, *, expires_at):
        self.applied.append((action, expires_at))
        if self.clock is not None:
            self.clock.now += self.dispatch_delay

    def release(self):
        self.releases += 1

    def close(self):
        self.release()
        self.closed = True
        if self.close_error:
            raise RuntimeError("sink close failed")


def builder():
    return HudObservationBuilder(HudCalibration(
        screen_width=16, screen_height=8,
        fuel_roi=(0, 0, 4, 4), rpm_roi=(12, 4, 16, 8),
    ))


def packet(index, *, at=None, episode=0, gameplay=True, value=None):
    captured_at = 10.0 + index / 30 if at is None else at
    pixels = np.full((8, 16, 3), index if value is None else value, dtype=np.uint8)
    return FramePacket(pixels, captured_at, captured_at, index, episode, gameplay)


def ready_mailbox(timing=None):
    timing = timing or TimingConfig()
    mailbox = ObservationMailbox(builder(), timing)
    for index in range(4):
        mailbox.publish(packet(index))
    return mailbox


def ready_loop(*, decide=None, timing=None, clock=None, sink=None):
    timing = timing or TimingConfig()
    clock = clock or Clock()
    sink = sink or Sink(clock)
    mailbox = ready_mailbox(timing)
    loop = ControlLoop(mailbox, decide or (lambda obs: np.array([0, 3, -1])),
                       sink, timing, clock=clock)
    return loop, mailbox, sink, clock


def test_default_cadence_is_thirty_capture_and_twenty_control():
    config = TimingConfig()
    assert config.capture_hz == 30
    assert config.control_hz == 20
    assert 1 / config.control_hz == 0.05


@pytest.mark.parametrize("kwargs", [
    {"capture_hz": 0}, {"control_hz": True}, {"control_hz": 31},
    {"max_frame_age_seconds": float("nan")},
    {"max_action_age_seconds": float("inf")},
    {"max_history_gap_seconds": -0.1},
    {"max_frame_age_seconds": 0.2},
    {"history_hz": 0}, {"history_hz": True}, {"history_hz": float("nan")},
    {"history_hz": 31},
])
def test_invalid_timing_is_rejected(kwargs):
    with pytest.raises(ValueError):
        TimingConfig(**kwargs)


def test_normalization_is_stable_and_argmax_is_per_decision():
    action, probabilities = normalized_action(np.array([1000, 1002, 999]))
    assert action is HCRAction.ACCELERATE
    assert all(np.isfinite(probabilities))
    assert sum(probabilities) == pytest.approx(1)
    assert probabilities[1] == max(probabilities)
    second_action, _ = normalized_action(np.array([-1, -2, 3]))
    assert second_action is HCRAction.BRAKE_REVERSE


@pytest.mark.parametrize("scores", [
    [0, 1], [[0, 1, 2]], [0, float("nan"), 1], [0, float("inf"), 1],
])
def test_nonfinite_or_wrong_shape_action_scores_are_rejected(scores):
    with pytest.raises(ValueError):
        normalized_action(scores)


@pytest.mark.parametrize("changes", [
    {"captured_at": float("nan")}, {"received_at": float("inf")},
    {"captured_at": -1}, {"captured_at": 11},
    {"sequence_id": True}, {"episode_id": -1}, {"gameplay": 1},
])
def test_invalid_frame_provenance_is_rejected(changes):
    with pytest.raises(ValueError):
        replace(packet(0), **changes)


def test_mailbox_has_four_chronological_frames_and_current_synchronized_crops():
    mailbox = ready_mailbox()
    snapshot = mailbox.snapshot()
    assert snapshot.valid_frames == 4
    assert snapshot.sequence_id == 3
    assert snapshot.captured_at == pytest.approx(10.1)
    assert snapshot.frame_timestamps == pytest.approx((10, 10 + 1 / 30, 10 + 2 / 30, 10.1))
    for index in range(4):
        assert np.all(snapshot.images["screen"][index * 3:(index + 1) * 3, 36, 80] == index)
    assert np.all(snapshot.images["fuel"] == 3)
    assert np.all(snapshot.images["rpm"] == 3)


def test_source_and_snapshot_arrays_cannot_mutate_mailbox():
    mailbox = ready_mailbox()
    source = packet(4, value=45)
    mailbox.publish(source)
    source.pixels.fill(200)
    snapshot = mailbox.snapshot()
    assert np.all(snapshot.images["fuel"] == 45)
    for image in snapshot.images.values():
        image.fill(0)
    assert np.all(mailbox.snapshot().images["fuel"] == 45)


def test_duplicate_or_reordered_frame_rejection_preserves_history():
    mailbox = ready_mailbox()
    before = mailbox.snapshot()
    for invalid in [packet(3), packet(4, at=10.09)]:
        with pytest.raises(ValueError, match="increase"):
            mailbox.publish(invalid)
    after = mailbox.snapshot()
    assert after.frame_timestamps == before.frame_timestamps
    assert after.sequence_id == before.sequence_id
    assert np.array_equal(after.images["screen"], before.images["screen"])


def test_episode_change_resets_history_and_rejects_old_episode():
    mailbox = ready_mailbox()
    generation = mailbox.snapshot().generation
    mailbox.publish(packet(0, at=11, episode=1, value=44))
    snapshot = mailbox.snapshot()
    assert snapshot.valid_frames == 1
    assert snapshot.generation > generation
    assert snapshot.episode_id == 1
    assert snapshot.frame_timestamps == (11,) * 4
    with pytest.raises(ValueError, match="episode"):
        mailbox.publish(packet(5, at=11.1, episode=0))


def test_excessive_history_gap_restarts_four_frame_warmup():
    mailbox = ready_mailbox()
    generation = mailbox.snapshot().generation
    mailbox.publish(packet(4, at=11))
    assert mailbox.snapshot().valid_frames == 1
    assert mailbox.snapshot().generation > generation


def test_non_gameplay_frame_clears_history_until_new_warmup():
    loop, mailbox, sink, clock = ready_loop()
    assert loop.tick()["status"] == "acted"
    mailbox.publish(packet(4, gameplay=False))
    assert mailbox.snapshot() is None
    clock.now = 10.14
    assert loop.tick()["status"] == "no_gameplay_frame"
    assert sink.releases == 1
    mailbox.publish(packet(5))
    clock.now = 10.17
    assert loop.tick()["status"] == "warming_history"
    assert len(sink.applied) == 1


def test_controller_waits_for_four_real_frames_not_reset_padding():
    timing = TimingConfig()
    mailbox = ObservationMailbox(builder(), timing)
    sink, clock = Sink(), Clock(10)
    loop = ControlLoop(mailbox, lambda obs: [0, 1, 0], sink, timing, clock=clock)
    for index in range(3):
        mailbox.publish(packet(index))
        clock.now = 10 + index / 30
        assert loop.tick()["status"] == "warming_history"
    assert not sink.applied
    mailbox.publish(packet(3))
    clock.now = 10.1
    assert loop.tick()["status"] == "acted"


def test_action_probabilities_and_timestamp_diagnostics_match_source_frame():
    loop, _, sink, _ = ready_loop(clock=Clock(10.11))
    result = loop.tick()
    assert result["status"] == "acted"
    assert result["source_sequence_id"] == 3
    assert result["action"] == "accelerate"
    assert result["frame_age_ms"] == pytest.approx(10)
    assert result["capture_to_dispatch_ms"] == pytest.approx(10)
    assert sum(result["action_probabilities"]) == pytest.approx(1)
    assert result["probabilities_are_calibrated_confidence"] is False
    assert result["effective_input_time_measured"] is False
    assert sink.applied == [(HCRAction.ACCELERATE, pytest.approx(10.2))]


def test_new_frame_can_change_action_immediately_without_one_second_vote():
    scores = iter(([0, 5, 0], [0, 0, 5]))
    loop, mailbox, sink, clock = ready_loop(decide=lambda obs: next(scores))
    assert loop.tick()["action"] == "accelerate"
    mailbox.publish(packet(4))
    clock.now = 10.15
    assert loop.tick()["action"] == "brake_reverse"
    assert [entry[0] for entry in sink.applied] == [HCRAction.ACCELERATE, HCRAction.BRAKE_REVERSE]
    assert sink.releases == 0


def test_duplicate_source_does_not_recompute_or_extend_held_action():
    calls = []
    loop, _, sink, clock = ready_loop(decide=lambda obs: calls.append(obs) or [0, 1, 0])
    assert loop.tick()["status"] == "acted"
    clock.now += 0.01
    assert loop.tick()["status"] == "no_new_frame"
    assert len(calls) == 1
    assert len(sink.applied) == 1
    assert sink.releases == 0
    clock.now = 10.16
    assert loop.tick()["status"] == "stale_frame"
    assert sink.releases == 1


@pytest.mark.parametrize("now,status", [(10.09, "invalid_clock"), (10.151, "stale_frame")])
def test_future_or_stale_capture_cannot_dispatch(now, status):
    loop, _, sink, _ = ready_loop(clock=Clock(now))
    assert loop.tick()["status"] == status
    assert not sink.applied
    assert sink.releases == 1


def test_future_receipt_time_cannot_dispatch():
    loop, mailbox, sink, clock = ready_loop()
    mailbox.publish(replace(packet(4), received_at=10.3))
    clock.now = 10.14
    assert loop.tick()["status"] == "invalid_clock"
    assert not sink.applied


def test_frame_published_after_tick_start_is_checked_against_current_time():
    loop, mailbox, sink, clock = ready_loop()
    original_snapshot = mailbox.snapshot
    first = True

    def snapshot_after_capture_arrives():
        nonlocal first
        if first:
            first = False
            mailbox.publish(packet(4))
            clock.now = 10.14
        return original_snapshot()

    mailbox.snapshot = snapshot_after_capture_arrives
    result = loop.tick()
    assert result["status"] == "acted"
    assert result["source_sequence_id"] == 4
    assert result["frame_age_ms"] == pytest.approx((10.14 - (10 + 4 / 30)) * 1000)
    assert len(sink.applied) == 1


@pytest.mark.parametrize("change", ["invalidate", "episode", "menu"])
def test_history_change_during_inference_prevents_old_decision(change):
    loop, mailbox, sink, _ = ready_loop()

    def decide(obs):
        if change == "invalidate":
            mailbox.invalidate()
        elif change == "episode":
            mailbox.publish(packet(0, at=10.12, episode=1))
        else:
            mailbox.publish(packet(4, gameplay=False))
        return [0, 1, 0]

    loop.decide = decide
    assert loop.tick()["status"] == "history_changed_during_inference"
    assert not sink.applied
    assert sink.releases == 1


def test_slow_inference_is_discarded_before_dispatch():
    loop, _, sink, clock = ready_loop()

    def decide(obs):
        clock.now += 0.11
        return [0, 1, 0]

    loop.decide = decide
    assert loop.tick()["status"] == "late_inference"
    assert not sink.applied
    assert sink.releases == 1


def test_exact_action_age_limit_is_rejected_before_dispatch():
    # Binary-exact timestamps make this a true boundary rather than rounding.
    timing = TimingConfig(max_action_age_seconds=0.125)
    loop, mailbox, sink, clock = ready_loop(timing=timing)
    mailbox.publish(packet(4, at=10.125))
    clock.now = 10.125

    def decide(obs):
        clock.now = 10.25
        return [0, 1, 0]

    loop.decide = decide
    assert loop.tick()["status"] == "late_inference"
    assert not sink.applied


def test_slow_dispatch_releases_control_and_marks_failure():
    clock = Clock()
    sink = Sink(clock, dispatch_delay=0.11)
    loop, _, _, _ = ready_loop(clock=clock, sink=sink)
    assert loop.tick()["status"] == "late_dispatch"
    assert len(sink.applied) == 1
    assert sink.releases == 1


@pytest.mark.parametrize("bad_result", [[0, float("nan"), 0], [0, 1]])
def test_invalid_policy_output_releases_controls_before_raising(bad_result):
    loop, _, sink, _ = ready_loop(decide=lambda obs: bad_result)
    with pytest.raises(ValueError):
        loop.tick()
    assert not sink.applied
    assert sink.releases == 1


def test_policy_exception_releases_controls_before_raising():
    def broken(obs):
        raise RuntimeError("inference failed")

    loop, _, sink, _ = ready_loop(decide=broken)
    with pytest.raises(RuntimeError, match="inference failed"):
        loop.tick()
    assert sink.releases == 1


def test_next_deadline_preserves_schedule_and_skips_missed_slots():
    assert next_deadline(1, 0.125, 1.01) == 1.125
    assert next_deadline(1, 0.125, 1.125) == 1.25
    assert next_deadline(1, 0.125, 1.76) == 1.875


class Source:
    def __init__(self, failure=None, stale=False, close_error=False):
        self.index = 0
        self.closed = False
        self.failure = failure
        self.stale = stale
        self.close_error = close_error

    def read_latest(self, timeout_seconds):
        if self.failure:
            raise self.failure
        now = time.monotonic()
        result = packet(self.index, at=now - (1 if self.stale else 0))
        self.index += 1
        return result

    def close(self):
        self.closed = True
        if self.close_error:
            raise RuntimeError("source close failed")


def test_short_concurrent_run_collects_and_controls_then_closes_resources():
    timing = TimingConfig(max_frame_age_seconds=0.2, max_action_age_seconds=0.3,
                          max_history_gap_seconds=0.2)
    mailbox = ObservationMailbox(builder(), timing)
    source, sink = Source(), Sink()
    loop = ControlLoop(mailbox, lambda obs: [0, 1, 0], sink, timing)
    result = run_controller(source, loop, duration_seconds=0.35)
    assert source.closed and sink.closed
    assert len(result["captures"]) >= 4
    assert any(tick["status"] == "acted" for tick in result["ticks"])
    assert result["training_performed"] is False
    assert result["live_readiness_established"] is False
    assert all(a["captured_at"] < b["captured_at"]
               for a, b in zip(result["captures"], result["captures"][1:]))


@pytest.mark.parametrize("source", [Source(failure=ValueError("bad frame")), Source(stale=True)])
def test_capture_worker_failure_is_propagated_and_controls_closed(source):
    timing = TimingConfig()
    mailbox = ObservationMailbox(builder(), timing)
    sink = Sink()
    loop = ControlLoop(mailbox, lambda obs: [0, 1, 0], sink, timing)
    with pytest.raises(RuntimeError, match="capture worker failed"):
        run_controller(source, loop, duration_seconds=0.2)
    assert source.closed and sink.closed
    assert not sink.applied


@pytest.mark.parametrize("failing", ["source", "sink"])
def test_cleanup_attempts_both_resources_even_when_one_close_raises(failing):
    timing = TimingConfig()
    source = Source(close_error=failing == "source")
    sink = Sink(close_error=failing == "sink")
    loop = ControlLoop(ObservationMailbox(builder(), timing), lambda obs: [0, 1, 0], sink, timing)
    with pytest.raises(RuntimeError, match=f"{failing} close failed"):
        run_controller(source, loop, duration_seconds=0.02)
    assert source.closed and sink.closed


@pytest.mark.parametrize("duration", [0, -1, 61, float("inf"), float("nan")])
def test_diagnostic_duration_is_bounded(duration):
    timing = TimingConfig()
    loop = ControlLoop(ObservationMailbox(builder(), timing), lambda obs: [0, 1, 0], Sink(), timing)
    with pytest.raises(ValueError):
        run_controller(Source(), loop, duration_seconds=duration)


def test_expiring_sink_preserves_repeated_action_and_closes_in_released_state():
    dispatched = []
    sink = ExpiringControlSink(dispatched.append)
    try:
        sink.apply(HCRAction.ACCELERATE, expires_at=time.monotonic() + 5)
        sink.apply(HCRAction.ACCELERATE, expires_at=time.monotonic() + 5)
        assert dispatched == [HCRAction.COAST, HCRAction.ACCELERATE]
        sink.apply(HCRAction.BRAKE_REVERSE, expires_at=time.monotonic() + 5)
        assert dispatched[-1] is HCRAction.BRAKE_REVERSE
    finally:
        sink.close()
    assert dispatched[-1] is HCRAction.COAST
    with pytest.raises(RuntimeError, match="closed"):
        sink.apply(HCRAction.ACCELERATE, expires_at=time.monotonic() + 1)


def test_watchdog_releases_expired_action_without_control_ticks():
    dispatched = []
    released = threading.Event()

    def dispatch(action):
        dispatched.append(action)
        if action is HCRAction.COAST and len(dispatched) > 1:
            released.set()

    sink = ExpiringControlSink(dispatch)
    try:
        sink.apply(HCRAction.ACCELERATE, expires_at=time.monotonic() + 0.04)
        assert released.wait(timeout=1), "expiry watchdog did not release the pedal"
        assert dispatched == [HCRAction.COAST, HCRAction.ACCELERATE, HCRAction.COAST]
        sink.apply(HCRAction.BRAKE_REVERSE, expires_at=time.monotonic() - 1)
        assert HCRAction.BRAKE_REVERSE not in dispatched
    finally:
        sink.close()


def test_dispatch_exception_after_side_effect_still_attempts_release():
    dispatched = []

    def dispatch(action):
        dispatched.append(action)
        if action is HCRAction.ACCELERATE:
            raise RuntimeError("acknowledgement lost after pressing pedal")

    sink = ExpiringControlSink(dispatch)
    try:
        with pytest.raises(RuntimeError):
            sink.apply(HCRAction.ACCELERATE, expires_at=time.monotonic() + 1)
        sink.release()
        assert dispatched[-1] is HCRAction.COAST
    finally:
        try:
            sink.close()
        except RuntimeError:
            # A latched transport error may be surfaced again on close.
            pass


def test_failed_coast_dispatch_retries_release_of_previously_held_pedal():
    held = HCRAction.COAST
    failed_once = False

    def dispatch(action):
        nonlocal held, failed_once
        if action is HCRAction.COAST and held is HCRAction.ACCELERATE and not failed_once:
            failed_once = True
            raise RuntimeError("release command failed")
        held = action

    sink = ExpiringControlSink(dispatch)
    try:
        sink.apply(HCRAction.ACCELERATE, expires_at=time.monotonic() + 1)
        with pytest.raises(RuntimeError):
            sink.apply(HCRAction.COAST, expires_at=time.monotonic() + 1)
        sink.release()
        assert held is HCRAction.COAST
    finally:
        try:
            sink.close()
        except RuntimeError:
            pass
