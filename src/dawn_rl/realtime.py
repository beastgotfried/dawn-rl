"""Bounded observation/control runtime. No Android streaming backend is supplied.

Capture and control have independent clocks. A source must supply fresh images
with source timestamps mapped into the host monotonic clock, not timestamps
invented when an old frame is received. A sink must hold a pedal until changed,
release on close, and enforce an independent command-expiry watchdog. The old
serial screenshot/longpress transport does not satisfy these contracts.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Callable, Protocol

import numpy as np

from .hcr import HCRAction
from .hud_observations import HudObservationBuilder


@dataclass(frozen=True)
class TimingConfig:
    capture_hz: float = 30.0
    control_hz: float = 20.0
    max_frame_age_seconds: float = 0.05
    max_action_age_seconds: float = 0.10
    max_history_gap_seconds: float = 0.075
    # Live fresh-head mode prepares every native arrival at capture_hz while
    # retaining this temporal spacing inside the four-frame observation.
    # None keeps the original consecutive-frame history.
    history_hz: float | None = None

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == "history_hz" and value is None:
                continue
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.control_hz > self.capture_hz:
            raise ValueError("control_hz must not exceed capture_hz")
        if self.max_frame_age_seconds > self.max_action_age_seconds:
            raise ValueError("frame age limit must not exceed action age limit")
        if self.history_hz is not None and self.history_hz > self.capture_hz:
            raise ValueError("history_hz must not exceed capture_hz")


@dataclass(frozen=True)
class FramePacket:
    pixels: np.ndarray
    captured_at: float
    received_at: float
    sequence_id: int
    episode_id: int
    gameplay: bool

    def __post_init__(self):
        for value in (self.captured_at, self.received_at):
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError("frame timestamps must be finite, nonnegative monotonic seconds")
        if self.captured_at > self.received_at:
            raise ValueError("frame captured after receipt: incompatible clocks")
        for value in (self.sequence_id, self.episode_id):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("frame and episode IDs must be nonnegative integers")
        if not isinstance(self.gameplay, bool):
            raise ValueError("gameplay must be an explicitly verified boolean")


@dataclass(frozen=True)
class ObservationSnapshot:
    images: dict[str, np.ndarray]
    captured_at: float
    received_at: float
    sequence_id: int
    episode_id: int
    generation: int
    valid_frames: int
    frame_timestamps: tuple[float, ...]


class ObservationMailbox:
    """One prepared snapshot plus four history frames; never a growing queue."""

    def __init__(self, builder: HudObservationBuilder, timing: TimingConfig):
        self.builder = builder
        self.timing = timing
        self._lock = threading.Lock()
        self._latest: ObservationSnapshot | None = None
        self._last: FramePacket | None = None
        self._generation = 0
        self._needs_reset = True

    def publish(self, packet: FramePacket) -> None:
        with self._lock:
            previous = self._last
            if previous is not None:
                if packet.episode_id < previous.episode_id:
                    raise ValueError("episode IDs must not go backwards")
                if packet.episode_id == previous.episode_id and (
                    packet.sequence_id <= previous.sequence_id or packet.captured_at <= previous.captured_at
                ):
                    raise ValueError("capture IDs and timestamps must increase within an episode")
            if not packet.gameplay:
                self._last = packet
                self._latest = None
                self._needs_reset = True
                self._generation += 1
                return
            reset = self._needs_reset or previous is None or packet.episode_id != previous.episode_id
            if previous is not None and packet.captured_at - previous.captured_at > self.timing.max_history_gap_seconds:
                reset = True
            method = self.builder.reset if reset else self.builder.append
            images = method(packet.pixels, timestamp_seconds=packet.captured_at, sequence_id=packet.sequence_id)
            if reset:
                self._generation += 1
            self._latest = ObservationSnapshot(
                images, packet.captured_at, packet.received_at, packet.sequence_id,
                packet.episode_id, self._generation, self.builder.valid_frames,
                self.builder.timestamps,
            )
            self._last = packet
            self._needs_reset = False

    def snapshot(self) -> ObservationSnapshot | None:
        with self._lock:
            value = self._latest
            if value is None:
                return None
            return ObservationSnapshot(
                {key: array.copy() for key, array in value.images.items()},
                value.captured_at, value.received_at, value.sequence_id,
                value.episode_id, value.generation, value.valid_frames, value.frame_timestamps,
            )

    def invalidate(self) -> None:
        with self._lock:
            self._latest = None
            self._needs_reset = True
            self._generation += 1


class FrameSource(Protocol):
    """Returns newest available frame; close must unblock read_latest promptly."""

    def read_latest(self, timeout_seconds: float) -> FramePacket | None: ...
    def close(self) -> None: ...


class HeldControlSink(Protocol):
    """Idempotent held state, not taps; deadlines use host monotonic seconds.

    apply() must return promptly and refresh the expiry without releasing a
    repeated action. Implementations must independently release on expiration
    even when inference stalls. close() must release all controls.
    """

    def apply(self, action: HCRAction, *, expires_at: float) -> None: ...
    def release(self) -> None: ...
    def close(self) -> None: ...


class ExpiringControlSink:
    """Persistent state plus an independent expiry thread.

    ``dispatch`` must implement fast, acknowledged held-state transitions;
    longpress/tap commands are incompatible. A blocked device connection can
    still prevent release: a live adapter needs a device-side fail-safe too.
    Errors in the watchdog are latched and surfaced by apply/close.
    """

    def __init__(self, dispatch: Callable[[HCRAction], None]):
        self.dispatch = dispatch
        self._condition = threading.Condition()
        self._action = HCRAction.COAST
        self._expires_at: float | None = None
        self._closed = False
        self._error: BaseException | None = None
        # Establish released state even when a previous owner left a pedal down.
        self.dispatch(HCRAction.COAST)
        self._worker = threading.Thread(target=self._watch, name="dawn-input-expiry", daemon=True)
        self._worker.start()

    def _release_locked(self):
        if self._action != HCRAction.COAST:
            self.dispatch(HCRAction.COAST)
        self._action = HCRAction.COAST
        self._expires_at = None

    def _watch(self):
        with self._condition:
            while not self._closed:
                if self._expires_at is None:
                    self._condition.wait()
                    continue
                delay = self._expires_at - time.monotonic()
                if delay > 0:
                    self._condition.wait(delay)
                    continue
                try:
                    self._release_locked()
                except BaseException as exc:
                    self._error = exc
                    return

    def apply(self, action: HCRAction, *, expires_at: float):
        if not isinstance(action, HCRAction):
            raise ValueError("action must be HCRAction")
        if not math.isfinite(expires_at):
            raise ValueError("expiry must be finite")
        with self._condition:
            if self._closed or self._error is not None:
                raise RuntimeError("control sink is closed or its watchdog failed") from self._error
            if expires_at <= time.monotonic():
                self._release_locked()
                return
            if action != self._action:
                # A lost acknowledgement may occur AFTER the pedal went down.
                # Record intent first so exception cleanup still sends release.
                previous_action = self._action
                self._action = action
                try:
                    self.dispatch(action)
                except BaseException as exc:
                    self._error = exc
                    # A failed COAST command also leaves the prior pedal's
                    # state uncertain. Retain a possibly-held state until an
                    # unconditional release succeeds.
                    self._action = previous_action if previous_action != HCRAction.COAST else action
                    try:
                        self.dispatch(HCRAction.COAST)
                        self._action = HCRAction.COAST
                        self._expires_at = None
                    finally:
                        self._condition.notify_all()
                    raise
            self._expires_at = expires_at if action != HCRAction.COAST else None
            self._condition.notify_all()

    def release(self):
        with self._condition:
            self._release_locked()
            self._condition.notify_all()

    def close(self):
        try:
            with self._condition:
                self._closed = True
                try:
                    self._release_locked()
                finally:
                    self._condition.notify_all()
        finally:
            self._worker.join(timeout=1)
        if self._error is not None:
            raise RuntimeError("input expiry watchdog failed") from self._error


class DecisionFunction(Protocol):
    def __call__(self, observation: dict[str, np.ndarray]) -> np.ndarray: ...


def normalized_action(logits: np.ndarray) -> tuple[HCRAction, tuple[float, ...]]:
    """Softmax then argmax at THIS tick, never voting across one second."""
    scores = np.asarray(logits, dtype=np.float64)
    if scores.shape != (3,) or not np.isfinite(scores).all():
        raise ValueError("decision must return three finite action logits")
    probabilities = np.exp(scores - scores.max())
    probabilities /= probabilities.sum()
    return HCRAction(int(probabilities.argmax())), tuple(float(x) for x in probabilities)


class ControlLoop:
    def __init__(self, mailbox: ObservationMailbox, decide: DecisionFunction,
                 sink: HeldControlSink, timing: TimingConfig, *, clock=time.monotonic):
        self.mailbox, self.decide, self.sink, self.timing = mailbox, decide, sink, timing
        self.clock = clock
        self._last_key: tuple[int, int, int] | None = None

    def _skip(self, status: str, started: float) -> dict:
        self.sink.release()
        return {"status": status, "tick_at": started}

    def tick(self) -> dict:
        """One decision, with freshness checks before AND after inference."""
        started = self.clock()
        snapshot = self.mailbox.snapshot()
        observed_at = self.clock()
        if snapshot is None:
            return self._skip("no_gameplay_frame", started)
        if snapshot.valid_frames < 4:
            return self._skip("warming_history", started)
        age = observed_at - snapshot.captured_at
        if age < 0 or snapshot.received_at > observed_at:
            return self._skip("invalid_clock", started)
        if age > self.timing.max_frame_age_seconds:
            return self._skip("stale_frame", started)
        key = (snapshot.generation, snapshot.episode_id, snapshot.sequence_id)
        if key == self._last_key:
            # Do not recompute/extend the old action on a duplicate source frame.
            # The sink's independent expiry remains in force.
            return {"status": "no_new_frame", "tick_at": started}
        try:
            action, probabilities = normalized_action(self.decide(snapshot.images))
            inferred_at = self.clock()
            latest = self.mailbox.snapshot()
            if latest is None or latest.generation != snapshot.generation:
                return self._skip("history_changed_during_inference", started)
            if inferred_at - snapshot.captured_at >= self.timing.max_action_age_seconds:
                return self._skip("late_inference", started)
            # Enough lifetime for the next nominal control tick, but never past
            # the maximum age of the image underlying this decision.
            expires_at = min(inferred_at + 2 / self.timing.control_hz,
                             snapshot.captured_at + self.timing.max_action_age_seconds)
            if expires_at <= inferred_at:
                return self._skip("late_inference", started)
            self.sink.apply(action, expires_at=expires_at)
            dispatched_at = self.clock()
            if dispatched_at >= expires_at:
                return self._skip("late_dispatch", started)
            self._last_key = key
            return {
                "status": "acted", "tick_at": started, "captured_at": snapshot.captured_at,
                "received_at": snapshot.received_at, "inferred_at": inferred_at,
                "dispatched_at": dispatched_at, "expires_at": expires_at,
                "source_sequence_id": snapshot.sequence_id, "episode_id": snapshot.episode_id,
                "history_timestamps": snapshot.frame_timestamps,
                "action": action.name.lower(), "action_probabilities": probabilities,
                "probabilities_are_calibrated_confidence": False,
                "frame_age_ms": age * 1000,
                "capture_to_dispatch_ms": (dispatched_at - snapshot.captured_at) * 1000,
                "effective_input_time_measured": False,
            }
        except BaseException:
            self.sink.release()
            raise


def next_deadline(deadline: float, period: float, now: float) -> float:
    """Skip missed slots; never send catch-up bursts after a stall."""
    following = deadline + period
    if following <= now:
        following += (math.floor((now - following) / period) + 1) * period
    return following


def run_controller(source: FrameSource, loop: ControlLoop, *, duration_seconds: float) -> dict:
    """Bounded diagnostic run; no learning or rollout optimization.

    Source timestamps must share time.monotonic's domain. Output records are
    bounded by duration; use a separate bounded writer for an indefinite run.
    A production input adapter and independent watchdog still need validation.
    """
    if not math.isfinite(duration_seconds) or not 0 < duration_seconds <= 60:
        raise ValueError("diagnostic duration must be in (0, 60] seconds")
    stop = threading.Event()
    errors: list[BaseException] = []
    captures: list[dict] = []
    ticks: list[dict] = []
    timing = loop.timing
    started = time.monotonic()
    deadline_end = started + duration_seconds

    def capture():
        deadline = started
        try:
            while not stop.is_set() and time.monotonic() < deadline_end:
                if stop.wait(max(0, deadline - time.monotonic())):
                    break
                packet = source.read_latest(timeout_seconds=1 / timing.capture_hz)
                if packet is not None:
                    now = time.monotonic()
                    if packet.received_at > now or now - packet.captured_at > timing.max_action_age_seconds:
                        loop.mailbox.invalidate()
                        raise ValueError("source returned a stale frame or incompatible clock")
                    loop.mailbox.publish(packet)
                    captures.append({"sequence_id": packet.sequence_id, "captured_at": packet.captured_at,
                                     "received_at": packet.received_at, "published_at": time.monotonic()})
                deadline = next_deadline(deadline, 1 / timing.capture_hz, time.monotonic())
        except BaseException as exc:
            loop.mailbox.invalidate()
            errors.append(exc)
            stop.set()

    worker = threading.Thread(target=capture, name="dawn-frame-capture", daemon=True)
    worker.start()
    deadline = started
    try:
        while not stop.is_set() and time.monotonic() < deadline_end:
            if stop.wait(max(0, deadline - time.monotonic())):
                break
            if time.monotonic() >= deadline_end:
                break
            ticks.append(loop.tick())
            deadline = next_deadline(deadline, 1 / timing.control_hz, time.monotonic())
    finally:
        stop.set()
        # Release even if shutdown of another resource fails.
        try:
            loop.sink.close()
        finally:
            try:
                source.close()
            finally:
                worker.join(timeout=2)
    if worker.is_alive():
        raise RuntimeError("frame source did not stop after close")
    if errors:
        raise RuntimeError("capture worker failed") from errors[0]
    elapsed = time.monotonic() - started
    return {"elapsed_seconds": elapsed, "captures": captures, "ticks": ticks,
            "training_performed": False, "live_readiness_established": False}


class TorchHudDecision:
    """Frozen model inference; no optimizer exists in this runtime."""

    def __init__(self, model, *, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.device = device

    def __call__(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        import torch
        inputs = {name: torch.from_numpy(value).unsqueeze(0).to(self.device)
                  for name, value in observation.items()}
        with torch.inference_mode():
            logits, _ = self.model(inputs)
        return logits[0].detach().cpu().numpy()
