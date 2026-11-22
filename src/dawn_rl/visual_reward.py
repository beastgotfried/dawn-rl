"""Conservative, optional HCR visual reward terms with explicit provenance.

Body angle is never scored against zero. The posture term is a bounded cost
only for continuously measured, prolonged near-vertical/inverted stagnation.
Missing evidence contributes no new reward and breaks its temporal streak.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time


@dataclass(frozen=True)
class VisualRewardConfig:
    refuel_bonus: float = 1.0
    stall_cost_per_second: float = 0.05
    stall_grace_seconds: float = 3.0
    stall_episode_cap: float = 2.0
    near_vertical_degrees: float = 80.0
    max_sample_gap_seconds: float = 0.25
    pending_refuel_seconds: float = 4.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")
        if not 0 < self.near_vertical_degrees <= 180:
            raise ValueError("near_vertical_degrees must be in (0, 180]")
        if self.max_sample_gap_seconds <= 0 or self.pending_refuel_seconds <= 0:
            raise ValueError("visual reward time bounds must be positive")


class VisualRewardShaper:
    """Observe the same genuine outcome frame used by the base reward.

Estimators are injected for deterministic offline tests. Live defaults are
the separately validated, versioned estimators; the UI gate stays external.
"""

    def __init__(self, config: VisualRewardConfig, *, fuel_estimator=None,
                 pose_estimator=None, refuel_tracker=None):
        if fuel_estimator is None or refuel_tracker is None:
            from .fuel_vision import estimate, RefuelTracker
            fuel_estimator = fuel_estimator or estimate
            refuel_tracker = refuel_tracker or RefuelTracker()
        if pose_estimator is None:
            from .pose_vision import estimate
            # NumPy percentile/unique lazily imports masked-array support on
            # its first pose measurement. Load it during construction, before
            # live controls open, without observing a frame or reward state.
            import numpy.ma
            pose_estimator = estimate
        self.config = config
        self.fuel_estimator = fuel_estimator
        self.pose_estimator = pose_estimator
        self.refuel_tracker = refuel_tracker
        self.reset()

    def reset(self):
        self.refuel_tracker.reset()
        self._context = None
        self._time = None
        self._sequence = None
        self._stall_started = None
        self._stall_distance = None
        self._stall_last_time = None
        self._stall_paid = 0.0
        self._pending_refuels = []
        self._paid_events = 0
        self.last_info = {}

    def _break_stall(self):
        self._stall_started = self._stall_distance = self._stall_last_time = None

    def observe(self, pixels, *, state, timestamp, sequence_id, episode_id,
                stream_epoch, generation, invalidations, distance_m,
                progress_deferred=False, state_confident=True):
        started = time.perf_counter()
        context = (episode_id, stream_epoch, generation, invalidations)
        valid_time = (type(timestamp) in (int, float) and math.isfinite(timestamp)
                      and type(sequence_id) is int and sequence_id >= 0)
        dt = timestamp - self._time if valid_time and self._time is not None else None
        contiguous = (valid_time and context == self._context and dt is not None
                      and 0 < dt <= self.config.max_sample_gap_seconds
                      and sequence_id > self._sequence)
        if self._context is not None and context[0] != self._context[0]:
            # Only a new episode resets the episode cost cap. A stream change
            # clears temporal evidence below without buying another cost cap.
            self.reset()
        if not contiguous:
            self.refuel_tracker.reset()
            self._pending_refuels.clear()
            self._break_stall()
        self._context = context
        self._time = timestamp if valid_time else None
        self._sequence = sequence_id if valid_time else None
        info = {"reward_refuel": 0.0, "reward_stall": 0.0,
                "fuel_fraction": None, "body_angle_deg": None,
                "near_vertical_stall_seconds": 0.0,
                "stall_penalty_episode_total": self._stall_paid,
                "refuel_detected": False, "refuel_events_paid": self._paid_events,
                "refuel_event_timestamp": None, "refuel_minimum_increase": None,
                "refuel_confirmation_samples": None, "refuel_confirmation_seconds": None,
                "refuel_source_sequence_id": None,
                "refuel_detector_version": 2 if getattr(self.refuel_tracker, "allow_full_topups", False) else 1,
                "refuel_detection_mode": None, "refuel_baseline_fraction": None,
                "refuel_minimum_sustained_fraction": None,
                "visual_reward_suppressed": None}
        eligible = state == "gameplay" and state_confident and valid_time and pixels is not None
        if not eligible:
            self.refuel_tracker.reset()
            self._pending_refuels.clear()
            self._break_stall()
            info["visual_reward_suppressed"] = "ineligible_frame"
        else:
            fuel = self.fuel_estimator(pixels, known_gameplay=True)
            pose = self.pose_estimator(pixels, known_gameplay=True)
            fraction = fuel.get("fill_fraction") if fuel.get("accepted") is True else None
            angle = pose.get("body_angle_deg") if pose.get("pose_accepted") is True else None
            if fraction is not None and (not math.isfinite(fraction) or not 0 <= fraction <= 1):
                raise ValueError("accepted fuel measurement is invalid")
            if angle is not None and (not math.isfinite(angle) or not -180 <= angle <= 180):
                raise ValueError("accepted pose measurement is invalid")
            info.update(fuel_fraction=fraction, body_angle_deg=angle)
            event = self.refuel_tracker.update(
                fuel, timestamp=timestamp, episode_id=episode_id,
                stream_id=(stream_epoch, generation, invalidations), sequence_id=sequence_id,
                state=state, stream_contiguous=bool(contiguous))
            if event is not None:
                self._pending_refuels.append(event)
                info["refuel_detected"] = True
                info.update(refuel_event_timestamp=event["timestamp"],
                            refuel_minimum_increase=event.get("minimum_sustained_increase"),
                            refuel_confirmation_samples=event.get("confirmation_samples"),
                            refuel_confirmation_seconds=event.get("confirmation_seconds"),
                            refuel_source_sequence_id=event.get("sequence_id"),
                            refuel_detection_mode=event.get("detection_mode"),
                            refuel_baseline_fraction=event.get("baseline_fraction"),
                            refuel_minimum_sustained_fraction=event.get("minimum_sustained_fraction"))
            self._pending_refuels = [e for e in self._pending_refuels
                                     if 0 <= timestamp-e["timestamp"] <= self.config.pending_refuel_seconds]
            trusted_distance = (not progress_deferred and type(distance_m) in (int, float)
                                and math.isfinite(distance_m))
            if trusted_distance:
                # Preserve the base collector's zero-on-deferred-progress
                # contract; a measured pickup can be paid once OCR recovers.
                count = len(self._pending_refuels)
                if count:
                    paid = self._pending_refuels[-1]
                    info.update(refuel_event_timestamp=paid["timestamp"],
                                refuel_minimum_increase=paid.get("minimum_sustained_increase"),
                                refuel_confirmation_samples=paid.get("confirmation_samples"),
                                refuel_confirmation_seconds=paid.get("confirmation_seconds"),
                                refuel_source_sequence_id=paid.get("sequence_id"),
                                refuel_detection_mode=paid.get("detection_mode"),
                                refuel_baseline_fraction=paid.get("baseline_fraction"),
                                refuel_minimum_sustained_fraction=paid.get("minimum_sustained_fraction"))
                info["reward_refuel"] = count * self.config.refuel_bonus
                self._paid_events += count
                self._pending_refuels.clear()
            else:
                info["visual_reward_suppressed"] = "distance_deferred"
            near_vertical = angle is not None and abs(angle) >= self.config.near_vertical_degrees
            if not trusted_distance or not near_vertical:
                self._break_stall()
            elif (self._stall_started is None or distance_m != self._stall_distance
                  or not contiguous):
                self._stall_started = self._stall_last_time = timestamp
                self._stall_distance = distance_m
            else:
                elapsed = timestamp-self._stall_started
                previous_elapsed = self._stall_last_time-self._stall_started
                charged_seconds = (max(0.0, elapsed-self.config.stall_grace_seconds)
                                   - max(0.0, previous_elapsed-self.config.stall_grace_seconds))
                cost = min(charged_seconds*self.config.stall_cost_per_second,
                           max(0.0, self.config.stall_episode_cap-self._stall_paid))
                info["reward_stall"] = -cost
                self._stall_paid += cost
                self._stall_last_time = timestamp
                info["near_vertical_stall_seconds"] = elapsed
        info.update(stall_penalty_episode_total=self._stall_paid,
                    refuel_events_paid=self._paid_events,
                    visual_measurement_ms=(time.perf_counter()-started)*1000)
        self.last_info = info
        return info["reward_refuel"]+info["reward_stall"]
